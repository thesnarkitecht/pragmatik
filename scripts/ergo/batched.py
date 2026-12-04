"""Packed speculative verification with separate attention, draft and output state per request."""
from copy import copy
from dataclasses import dataclass, field
import time

import mlx.core as mx

from tp_bench import TAPS
from native_decode import backend


@dataclass
class Sequence:
    index: int
    prompt: list
    limit: int
    width: int
    draft: object
    offset: int = 0
    cache: list = field(default_factory=lambda: [None] * 64)
    output: list = field(default_factory=list)
    first: float = 0.0
    done: bool = False
    accepted: int = 0
    proposed: int = 0
    discarded: int = 0
    lookup: object = None
    native_verified_blocks: int = 0
    lookup_blocks: int = 0
    lookup_accepted: int = 0

    def trim(self, count):
        if count:
            self.cache = [(k[:, :, :-count], v[:, :, :-count]) for k, v in self.cache]
            self.offset -= count
            if self.draft:
                self.draft.trim(count)


def run_batch(model, prototype, draft_head, requests, stops, notify, cancelled=None):
    started = time.perf_counter()
    streams = []
    native = backend()
    for i, (prompt, limit, width) in enumerate(requests):
        draft = copy(prototype) if prototype is not None and width else None
        if draft is not None:
            draft.reset()
            draft.ane_enabled = False
        state=Sequence(i,prompt,limit,width,draft)
        if width and getattr(model, "prompt_lookup_enabled", False):
            state.lookup = native.DecodeState(prompt, True, getattr(model,"prompt_lookup_limit",15))
        streams.append(state)
    model.reset()

    def commit(state, tokens):
        added = []
        for token in tokens:
            state.output.append(token)
            added.append(token)
            if token in stops or len(state.output) == state.limit:
                state.done = True
                break
        if state.lookup is not None:
            state.lookup.append(added)
        now = time.perf_counter()
        if not state.first:
            state.first = now
        if notify is not None:
            notify(state.index, "tokens", added)
            if state.done:
                elapsed = now - state.first
                notify(state.index, "done", dict(
                    ids=state.output,decode_loop="packed",native_verified_blocks=state.native_verified_blocks,lookup_blocks=state.lookup_blocks,lookup_accepted=state.lookup_accepted,ttft_s=round(state.first-started,4),
                    decode_tok_s=round((len(state.output)-1)/elapsed,3) if elapsed>0 else None,
                    total_s=round(now-started,4), cached_prompt_tokens=0, ane_blocks=0,
                    draft_proposed=state.proposed, draft_accepted=state.accepted, rechecked=0,
                    discarded_draft_blocks=state.discarded, batch_size=len(streams)))

    def forward(segments, verification):
        x, taps = model.forward_packed(segments, TAPS)
        rows = []
        partitions = []
        draft_caches = []
        start = 0
        for state, tokens in segments:
            end = start + len(tokens)
            if state.draft is not None:
                state.draft.observe({i:v[start:end] for i,v in taps.items()}, eager=False)
                draft_caches.append(state.draft.cache)
            if verification:
                rows.extend(range(start,end))
                partitions.append((state, len(tokens)))
            elif state.offset == len(state.prompt):
                rows.append(end-1)
                partitions.append((state, 1))
            start = end
        if rows:
            h = x if len(rows)==start else x[mx.array(rows)]
            prediction = model.greedy_ids(h)
            mx.eval(prediction, draft_caches)
            tokens = prediction.tolist()
        else:
            mx.eval(x, draft_caches)
            tokens = []
        model.comm._last = None
        start = 0
        result = {}
        for state, count in partitions:
            result[state.index] = tokens[start:start+count]
            start += count
        return result

    # Cap combined prefill rows so even four simultaneous prompts fit the tested working set.
    rounds=0
    def poll():
        nonlocal rounds
        rounds+=1
        if cancelled is not None and rounds%8==0:
            for state, flag in zip(streams,cancelled()):
                if flag and not state.done:
                    state.done=True
                    if notify:notify(state.index,"cancelled",None)
    while pending := [s for s in streams if not s.done and s.offset < len(s.prompt)]:
        poll()
        pending=[s for s in pending if not s.done]
        if not pending:break
        chunk = 64 // len(pending)
        segments = [(s,s.prompt[s.offset:s.offset+chunk]) for s in pending]
        predictions = forward(segments, False)
        for s in pending:
            if s.index in predictions:
                commit(s, predictions[s.index])

    while active := [s for s in streams if not s.done]:
        poll()
        active=[s for s in active if not s.done]
        if not active:break
        proposals = {s.index: [] for s in active}
        widths = [(s,min(s.width,s.limit-len(s.output)-1)) for s in active if not s.discarded]
        proposing=[]
        copied=set()
        for s,n in widths:
            if n<=0:continue
            guess=s.lookup.propose(s.limit-len(s.output)-1) if s.lookup is not None else None
            if guess is None:
                proposing.append((s,n))
            else:
                proposals[s.index] = guess
                copied.add(s.index)
                s.lookup_blocks+=1
        if proposing:
            guesses = draft_head.propose_many([(s.draft,s.output[-1],n) for s,n in proposing])
            for (s,_), values in zip(proposing, guesses):
                if all(0 <= token < model.cfg["vocab_size"] for token in values):
                    proposals[s.index] = values
                else:
                    s.discarded += 1
        segments = [(s,[s.output[-1],*proposals[s.index]]) for s in active]
        actual = forward(segments, True)
        for s in active:
            guess, target = proposals[s.index], actual[s.index]
            matched, verified = native.verify_block(guess, target)
            s.native_verified_blocks += int(bool(guess))
            if s.index in copied:
                s.lookup_accepted+=matched
                if matched<min(4,len(guess)):s.lookup=None
            s.proposed += len(guess)
            s.accepted += matched
            s.trim(len(guess)-matched)
            commit(s, verified)

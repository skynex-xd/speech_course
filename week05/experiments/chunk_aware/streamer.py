"""Cache-based streaming inference (homework, part 2).

    streamer = Streamer(model, chunk=8, left=128)
    state = streamer.init_state()
    for piece in audio_pieces:                  # any lengths, e.g. 10 ms
        tokens, enc, state = streamer.step(piece, state)
    tokens, enc, state = streamer.flush(state)  # end of stream

step() returns the tokens emitted after this piece of audio and the encoder frames computed
(enc [n, 768]; check.py compares them with model.encode(..., chunk, left) and decodes them itself).
Everything the engine remembers must be in `state` (tensors, numbers, lists of them): check.py creates a
new Streamer object for every call, and `state` must not grow with the length of the stream.
"""

import torch
import torch.nn.functional as F


class Streamer:
    def __init__(self, model, chunk: int, left: int):
        assert chunk > 0 and left > 0, "streaming needs chunk >= 1 and left >= 1 frames"
        self.m, self.chunk, self.left = model, chunk, left

    def init_state(self):
        """State of a new stream. You may change it, but keep everything the engine remembers here."""
        enc, dev = self.m.encoder, next(self.m.parameters()).device
        d = enc.layers[0].norm_out.normalized_shape[0]
        return {
            "audio": torch.zeros(0, device=dev),        # samples not yet used by a whole mel frame
            "sub1": torch.zeros(64, 2, device=dev),     # inputs of subsampling conv 1 (2 = left zero padding)
            "sub2": torch.zeros(d, 2, device=dev),      # inputs of subsampling conv 2
            "frames": torch.zeros(0, d, device=dev),    # encoder-input frames waiting for a full chunk
            "pos": 0,                                   # position of the next chunk (rotary)
            "kv": [None] * len(enc.layers),             # per layer: K, V of the last `left` frames
            "conv": [None] * len(enc.layers),           # per layer: last k//2 depthwise-conv inputs
            "dec": None,                                # RNN-T decoder state (model.rnnt.greedy)
        }

    def _mel(self, audio, state):
        wav = torch.cat((state["audio"], audio))

        if wav.numel() < 320:
            state["audio"] = wav
            return wav.new_empty(64, 0)

        mel = self.m.features.mel(wav[None])[0].clamp(1e-9, 1e9).log()

        state["audio"] = wav[160 * mel.size(-1):].clone()

        return mel

    def _subsample(self, x, state, key, conv, final=False):
        buf = torch.cat((state[key], x), dim=-1)

        if final:
            buf = F.pad(buf, (0, 2))

        if buf.size(-1) < 5:
            state[key] = buf
            return buf.new_empty(conv.out_channels, 0)

        y = F.conv1d(
            buf[None],
            conv.weight,
            conv.bias,
            stride=2
        ).relu()[0]

        state[key] = buf[:, 2 * y.size(-1):].clone()

        return y

    def _encode_chunk(self, frames, state):
        x = frames[None]
        T = x.size(1)

        pos = torch.arange(
            state["pos"],
            state["pos"] + T,
            device=x.device
        )

        pad = torch.zeros(
            1, T, dtype=torch.bool, device=x.device
        )

        for i, layer in enumerate(self.m.encoder.layers):

            x = x + 0.5 * layer.feed_forward1(
                layer.norm_feed_forward1(x)
            )

            q, k, v = layer.self_attn.qkv(
                layer.norm_self_att(x), pos
            )

            if state["kv"][i] is not None:
                old_k, old_v = state["kv"][i]
                k = torch.cat((old_k, k), dim=2)
                v = torch.cat((old_v, v), dim=2)

            mask = torch.ones(
                1, T, k.size(2),
                dtype=torch.bool, device=x.device
            )

            x = x + layer.self_attn.attend(q, k, v, mask)

            state["kv"][i] = (
                k[:, :, -self.left:].clone(),
                v[:, :, -self.left:].clone()
            )

            c = layer.conv.pre(layer.norm_conv(x), pad)

            conv = layer.conv.depthwise_conv
            r = conv.kernel_size[0] // 2

            prev = state["conv"][i]

            if prev is None:
                prev = c.new_zeros(1, c.size(1), r)

            buf = torch.cat((prev, c), dim=-1)

            y = F.conv1d(
                F.pad(buf, (0, r)),
                conv.weight,
                conv.bias,
                groups=conv.groups
            )

            state["conv"][i] = (
                buf[..., -r:].clone()
                if r else buf[..., :0].clone()
            )

            x = x + layer.conv.post(y)

            x = x + 0.5 * layer.feed_forward2(
                layer.norm_feed_forward2(x)
            )

            x = layer.norm_out(x)

        state["pos"] += T

        return self.m.encoder.out_proj(x)[0]

    def _drain(self, frames, state, final=False):
        pending = torch.cat(
            (state["frames"], frames), dim=0
        )

        encs = []
        offset = 0

        while pending.size(0) - offset >= self.chunk:
            encs.append(
                self._encode_chunk(
                    pending[offset:offset + self.chunk],
                    state
                )
            )
            offset += self.chunk

        if final and offset < pending.size(0):
            encs.append(
                self._encode_chunk(pending[offset:], state)
            )
            offset = pending.size(0)

        state["frames"] = pending[offset:].clone()

        if not encs:
            return [], pending.new_empty(0, 768), state

        enc = torch.cat(encs, dim=0)

        lengths = torch.tensor(
            [enc.size(0)], device=enc.device
        )

        out, state["dec"] = self.m.rnnt.greedy(
            enc[None], lengths, state["dec"]
        )

        return out[0][0], enc, state

    @torch.no_grad()
    def step(self, audio, state):
        audio = audio.to(state["audio"])

        mel = self._mel(audio, state)

        convs = self.m.encoder.pre_encode.conv

        x = self._subsample(
            mel, state, "sub1", convs[0]
        )

        x = self._subsample(
            x, state, "sub2", convs[2]
        )

        return self._drain(
            x.transpose(0, 1), state
        )

    @torch.no_grad()
    def flush(self, state):
        convs = self.m.encoder.pre_encode.conv

        mel = state["sub1"].new_empty(64, 0)

        x = self._subsample(
            mel, state, "sub1", convs[0],
            final=True
        )

        x = self._subsample(
            x, state, "sub2", convs[2],
            final=True
        )

        tokens, enc, _ = self._drain(
            x.transpose(0, 1),
            state,
            final=True
        )

        return tokens, enc, self.init_state()
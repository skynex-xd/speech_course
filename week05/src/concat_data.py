import random
import torch

class ConcatDataset(torch.utils.data.Dataset):
    def __init__(self, base, seed=0, max_dur=20.0, gap_sec=0.15):
        self.base = base
        self.gap_samples = int(gap_sec * 16000)
        indices = list(range(len(base)))
        random.Random(seed).shuffle(indices)
        split = len(indices) // 2
        self.groups = [[i] for i in indices[:split]]
        current = []
        duration = 0.0

        for i in indices[split:]:
            dur = base.rows[i]["duration"]
            extra = dur + (gap_sec if current else 0.0)

            if current and (len(current) >= 3 or duration + extra > max_dur):
                self.groups.append(current)
                current = []
                duration = 0.0

            duration += dur + (gap_sec if current else 0.0)
            current.append(i)

        if current:
            self.groups.append(current)

        self.rows = []

        for group in self.groups:
            self.rows.append({
                "duration": (sum(base.rows[i]["duration"] for i in group) + gap_sec * (len(group) - 1)),
                "text": " ".join(base.rows[i]["text"] for i in group)
            })

    def __len__(self):
        return len(self.groups)

    def __getitem__(self, i):
        group = self.groups[i]
        parts = []

        for j, idx in enumerate(group):
            wav = self.base[idx]["wav"]
            if j > 0:
                parts.append(wav.new_zeros(self.gap_samples))
            parts.append(wav)

        wav = torch.cat(parts)
        row = self.rows[i]
        tokens = torch.tensor(self.base.tokenizer.encode(row["text"]), dtype=torch.long)
        return {"idx": i, "row": row, "wav": wav, "tokens": tokens}

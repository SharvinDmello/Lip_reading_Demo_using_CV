"""Visual speech recognition: mouth crops in, text out. Auto-AVSR model trained on LRS3."""
import json
from argparse import Namespace
from pathlib import Path

import torch

from .espnet.nets.batch_beam_search import BatchBeamSearch
from .espnet.nets.pytorch_backend.e2e_asr_transformer import E2E
from .espnet.nets.pytorch_backend.lm.transformer import TransformerLM
from .espnet.nets.scorers.length_bonus import LengthBonus

HERE = Path(__file__).parent
WEIGHTS = HERE.parent / "weights"
FPS = 25  # the model only understands 25 frames per second


def _conf(path):
    conf = json.loads(path.read_text())
    return Namespace(**(conf if isinstance(conf, dict) else conf[2]))


class LipReader:
    def __init__(self, device=None, beam=20):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        units = (HERE / "tokens.txt").read_text(encoding="utf-8").splitlines()
        self.tokens = ["<blank>"] + [u.split()[0] for u in units] + ["<eos>"]
        n = len(self.tokens)

        self.model = E2E(n, _conf(WEIGHTS / "vsr.json"))
        self.model.load_state_dict(torch.load(WEIGHTS / "vsr.pth", map_location="cpu", weights_only=True))
        self.model.to(self.device).eval()

        lm = TransformerLM(n, _conf(WEIGHTS / "lm.json"))
        lm.load_state_dict(torch.load(WEIGHTS / "lm.pth", map_location="cpu", weights_only=True))

        self.search = BatchBeamSearch(
            beam_size=beam,
            vocab_size=n,
            weights=dict(decoder=0.9, ctc=0.1, lm=0.3, length_bonus=0.0),
            scorers=dict(self.model.scorers(), lm=lm, length_bonus=LengthBonus(n)),
            sos=n - 1,
            eos=n - 1,
            token_list=self.tokens,
            pre_beam_score_key="decoder",
        ).to(self.device).eval()

    @torch.inference_mode()
    def __call__(self, crops):
        """crops: uint8 array (T, 96, 96) at 25 fps."""
        x = torch.from_numpy(crops[:, 4:92, 4:92].copy()).to(self.device).float() / 255
        x = ((x - 0.421) / 0.165).unsqueeze(0)
        best = self.search(self.model.encode(x))
        if not best:
            return ""
        ids = best[0].asdict()["yseq"][1:]
        text = "".join(self.tokens[int(i)] for i in ids).replace("<eos>", "")
        return text.replace("\u2581", " ").strip()

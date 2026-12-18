"""
Runtime fixes for the `overcomplete` library, applied by importing this module
(done automatically by `src/__init__.py`, so any `from src import ...` applies them).

Works on overcomplete 0.2.8 (unmodified or with the hand-patched BatchTopKSAE) and on
the current upstream main. Applying twice is harmless.

1. Stale eval-mode dictionary (DictionaryLayer, RelaxedArchetypalDictionary).
   `.eval()` caches the dictionary in `_fused_dictionary`, a plain attribute. Neither
   `load_state_dict` nor `.to()/.cuda()/.double()` refreshed it, so a model put in eval
   mode *before* loading kept decoding (and, for MP/OMP, encoding) with its random init.
   Fix: the cache is rebuilt after loading and after device/dtype moves, and is
   built if missing. It is also left out of copies, which fixes `copy.deepcopy`
   of a model in eval mode (it used to raise "Only Tensors created explicitly by the
   user (graph leaves) support the deepcopy protocol").

2. BatchTopKSAE.running_threshold not saved.
   It was a plain attribute, so it was missing from state_dict and did not follow
   `.to(device)`. Fix: it is a buffer named `running_threshold` (NaN = not initialized),
   the same layout as the hand-patched version, so existing checkpoints load as is.
   Checkpoints without the key (saved by an unpatched version) also load, leaving the
   threshold uninitialized.
"""
import torch
from overcomplete.sae import BatchTopKSAE, DictionaryLayer, RelaxedArchetypalDictionary

_FLAG = "_mmg_overcomplete_fixes"


# ----------------------------------------------------------------------------------------
# 1. fused dictionary cache
# ----------------------------------------------------------------------------------------

def _refresh_fused_dictionary(self):
    """Recompute the eval-mode cache from the current parameters (library's own code path)."""
    was_training = self.training
    self.training = True  # get_dictionary computes from the parameters only in train mode
    try:
        fused = type(self)._mmg_orig_get_dictionary(self)
    finally:
        self.training = was_training
    self._fused_dictionary = fused if not was_training else None


def _patch_dictionary_class(cls):
    if getattr(cls, _FLAG, False):
        return
    cls._mmg_orig_get_dictionary = cls.get_dictionary
    orig_load = cls._load_from_state_dict
    orig_apply = cls._apply

    def get_dictionary(self):
        if not self.training and self._fused_dictionary is None:
            _refresh_fused_dictionary(self)
        return cls._mmg_orig_get_dictionary(self)

    def train(self, mode=True):
        # the original returned None for RelaxedArchetypalDictionary; also drop the cache in train mode
        torch.nn.Module.train(self, mode)
        if mode:
            self._fused_dictionary = None
        else:
            _refresh_fused_dictionary(self)
        return self

    def _load_from_state_dict(self, *args, **kwargs):
        orig_load(self, *args, **kwargs)
        self._fused_dictionary = None  # rebuilt from the loaded weights when needed

    def _apply(self, fn, *args, **kwargs):
        out = orig_apply(self, fn, *args, **kwargs)
        self._fused_dictionary = None  # rebuilt on the new device / dtype when needed
        return out

    def __getstate__(self):
        # the cache carries an autograd graph, which made copy.deepcopy fail in eval mode;
        # leave it out of copies / pickles, it is rebuilt when needed
        state = self.__dict__.copy()
        state["_fused_dictionary"] = None
        return state

    cls.get_dictionary = get_dictionary
    cls.train = train
    cls._load_from_state_dict = _load_from_state_dict
    cls._apply = _apply
    cls.__getstate__ = __getstate__
    setattr(cls, _FLAG, True)


# ----------------------------------------------------------------------------------------
# 2. BatchTopK running threshold as a buffer
# ----------------------------------------------------------------------------------------

def _ensure_threshold_buffer(self, value=None):
    """Make `running_threshold` a buffer, keeping `value` (tensor or None) if given."""
    if "running_threshold" in self._buffers:
        return
    self.__dict__.pop("running_threshold", None)
    device = getattr(self, "device", "cpu")
    t = torch.tensor(float("nan"), device=device)
    if isinstance(value, torch.Tensor):
        t = value.detach().to(t.device, t.dtype).reshape(())
    self.register_buffer("running_threshold", t)


def _threshold_is_set(self):
    return bool(torch.isfinite(self.running_threshold).all())


def _patch_batchtopk():
    cls = BatchTopKSAE
    if getattr(cls, _FLAG, False):
        return
    orig_init = cls.__init__
    orig_load = cls._load_from_state_dict
    orig_setstate = cls.__setstate__

    def __init__(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        _ensure_threshold_buffer(self)

    def encode(self, x):
        pre_codes, codes = self.encoder(x)
        if self.training:
            flattened = codes.view(-1)
            topk_vals, _ = torch.topk(flattened, self.top_k)
            current_threshold = topk_vals[-1]
            if not _threshold_is_set(self):
                self.running_threshold.copy_(current_threshold.detach())
            else:
                self.running_threshold.mul_(self.threshold_momentum).add_(
                    (1 - self.threshold_momentum) * current_threshold.detach())
            threshold = current_threshold
        else:
            assert _threshold_is_set(self), "Running threshold is not initialized."
            threshold = self.running_threshold
        mask = (codes >= threshold).float().detach()
        return pre_codes, codes * mask

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        # checkpoints from an unpatched overcomplete have no threshold: keep it uninitialized
        key = prefix + "running_threshold"
        if key not in state_dict:
            state_dict[key] = self.running_threshold.detach().clone().fill_(float("nan"))
        orig_load(self, state_dict, prefix, *args, **kwargs)

    def __setstate__(self, state):
        # whole models pickled by an unpatched overcomplete store the threshold as an attribute
        old = state.pop("running_threshold", None) if "running_threshold" not in state.get("_buffers", {}) else None
        orig_setstate(self, state)
        _ensure_threshold_buffer(self, old)

    cls.__init__ = __init__
    cls.encode = encode
    cls._load_from_state_dict = _load_from_state_dict
    cls.__setstate__ = __setstate__
    setattr(cls, _FLAG, True)


def apply():
    _patch_dictionary_class(DictionaryLayer)
    _patch_dictionary_class(RelaxedArchetypalDictionary)
    _patch_batchtopk()


apply()

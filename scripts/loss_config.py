"""Explicit run-level overrides of the native D2 speech EOS loss."""

import math
from numbers import Real

import torch


def speech_eos_weight(config):
    value = config.get("talker_codec_eos_weight", 20.0)
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not math.isfinite(value)
        or value <= 0
    ):
        raise ValueError("talker_codec_eos_weight must be a finite positive number")
    return float(value)


def talker_frozen(config):
    value = config.get("freeze_talker", False)
    if not isinstance(value, bool):
        raise ValueError("freeze_talker must be true or false")
    return value


def loss_numerators(text, speech, config):
    """Stack the text and speech-code loss numerators for one update.

    With ``freeze_talker`` the speech term is detached, so only the text loss is trained. The
    Talker's parameters then receive no gradient, and the optimizer leaves parameters without
    a gradient unchanged. The speech term is still computed and logged, which shows whether
    the frozen Talker keeps working as the Thinker changes.
    """
    return torch.stack((text, speech.detach() if talker_frozen(config) else speech))


def configure_loss(model, config):
    model.talker_codec_eos_weight = speech_eos_weight(config)
    return dict(
        talker_codec_eos_weight=model.talker_codec_eos_weight,
        text_response_weight=model.assistant_start_weight,
        text_interrupt_weight=model.assistant_end_weight,
        freeze_talker=talker_frozen(config),
    )

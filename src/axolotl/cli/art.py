"""CLI banner ASCII art utils."""

from axolotl.utils.distributed import is_main_process

AXOLOTL_LOGO = r"""
     _      _      __  __
    | |    | |    |  \/  |
    | |    | |    | |\/| |   LLM Fine-Tuning & Alignment Engine
    | |___ | |___ | |  | |   Config-Driven Post-Training | SFT • DPO • GRPO
    |_____||_____||_|  |_|
"""

HAS_PRINTED_LOGO = False


def print_axolotl_text_art() -> None:
    """Prints CLI banner ASCII art."""

    global HAS_PRINTED_LOGO
    if HAS_PRINTED_LOGO:
        return
    if is_main_process():
        HAS_PRINTED_LOGO = True
        print(AXOLOTL_LOGO)

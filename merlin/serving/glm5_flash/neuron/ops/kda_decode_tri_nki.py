"""glm-agentx-uc-c64 plan 14 step 1: the MTP k = 2 verify's KDA decode kernel, chains of 3 rows
(`kda_decode_fused_nki._fused_decode`, already parametric in the chain length). A module of its own, so the served
kernels' file, and with it their compile-cache keys, stays as it was."""

from . import kda_decode_fused_nki as _KF


def kda_decode_fused_tkg_ip_q_tri(x, w_in_t, w_b_t, conv_rows, ssm_rows, slots, slots_out, conv_t, f_bt, g_bt, aux,
                                  o_proj_t):
    """`kda_decode_fused_tkg_ip_q_quad` at chains of 3 rows (impl rev p14s1.1): rows 3 i .. 3 i + 2 are consecutive
    positions of ONE request, read once from slots[3 i]; each later row starts from the previous row's post-row state and
    conv taps; row b's post-row state and taps go to slots_out[b] -> (part, yq, yinx)."""
    return _KF._fused_decode(x, w_in_t, w_b_t, conv_rows, ssm_rows, slots, conv_t, f_bt, g_bt, aux, o_proj_t, True,
                             stage="B", q="TCG", slots_out=slots_out, chain=3)

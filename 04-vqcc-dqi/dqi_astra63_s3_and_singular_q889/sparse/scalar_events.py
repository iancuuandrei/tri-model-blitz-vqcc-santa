# SPDX-License-Identifier: Apache-2.0
"""Replace the m4 call-number handoff planner with semantic source masks."""
def install(V, out, negative=False, trace=False, only_unconditional=True):
    assert only_unconditional and not negative
    # The converter now owns each mask until it is repaid by the matching inverse.
    def finish():
        import fusion_core
        fusion_core.assert_settled(out)
    return finish

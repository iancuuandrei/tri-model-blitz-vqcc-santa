# SPDX-License-Identifier: Apache-2.0
"""Optional installation at the existing 890-wire v12 converter entry point."""


def install(window=11, transpose=True):
    import transpose14_window as w
    if window not in (8,9,10,11):
        raise ValueError('the inherited 17/14 placements leave frames 1..11 available')
    w.WINDOWS={17,14,window}
    w.TRANSPOSE_WINDOWS={17,14}|({window} if transpose else set())
    return dict(extra_window=window,extra_transpose=transpose,
                forward_frames=sorted(w.WINDOWS,reverse=True),transpose_frames=sorted(w.TRANSPOSE_WINDOWS,reverse=True))

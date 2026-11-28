# SPDX-License-Identifier: Apache-2.0
"""dc_mailbox / dc_fused_kernels connectors with the ping-pong FFN schedule.

Importing this module patches MailboxTransport's FFN-side methods (patch.py).
FusedTransport subclasses MailboxTransport without touching the FFN side, so
both connectors pick the schedule up. integration.py registers whichever one
matches the overlays enabled before dc_pingpong.
"""
from optimizations.dc_mailbox import transport as _mailbox
from optimizations.dc_mailbox.connector import MailboxConnector
from optimizations.dc_fused_kernels.connector import FusedConnector  # import only; builds nothing
from optimizations.dc_pingpong.patch import install

install(_mailbox.MailboxTransport, _mailbox.LINE)


class PingPongMailboxConnector(MailboxConnector):
    pass


class PingPongFusedConnector(FusedConnector):
    pass

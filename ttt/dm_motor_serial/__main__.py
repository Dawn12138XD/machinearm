"""Check whether the firmware replies to read-only USART requests."""

import os
import re
import sys
from time import monotonic

from . import ALL_STATE, PONG, DmMotorSerial, decode_joint_states


def wait_for_frame(link, command, timeout=1.0):
    deadline = monotonic() + timeout
    while monotonic() < deadline:
        try:
            received, payload = link.read_frame()
        except TimeoutError:
            continue
        if received == command:
            return payload
    raise TimeoutError(f"no response 0x{command:02X}")


def main():
    port = os.environ.get("ARM_COM_PORT", "").strip().upper()
    if not re.fullmatch(r"COM[1-9][0-9]*", port):
        print("Enter a Windows port such as COM3.", file=sys.stderr)
        return 1

    try:
        with DmMotorSerial(port) as link:
            link.ping()
            if wait_for_frame(link, PONG):
                raise ValueError("invalid PONG payload")
            link.request_joint_states()
            states = decode_joint_states(wait_for_frame(link, ALL_STATE))
    except ImportError:
        print("Install the USART plugin dependencies in t88.", file=sys.stderr)
        return 1
    except (OSError, ValueError) as exc:
        print(f"USART check failed on {port}: {exc}", file=sys.stderr)
        return 1

    print(f"{port}: PONG and {len(states)} joint records received.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Opt-in via PYTHONPATH in the offline acceptance test. Inherited by child interpreters."""

import sys
import os


def deny_network(event, args):
    if event in {
        "socket.connect",
        "socket.getaddrinfo",
        "socket.sendto",
        "socket.bind",
        "socket.gethostbyname",
        "urllib.Request",
    }:
        raise PermissionError("offline acceptance guard blocked " + event)


sys.addaudithook(deny_network)
os.environ["COMMONS_OFFLINE_GUARD"] = "on"

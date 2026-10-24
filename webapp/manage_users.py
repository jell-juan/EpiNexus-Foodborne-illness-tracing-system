"""Manage EpiNexus accounts from the terminal.

    python webapp/manage_users.py list
    python webapp/manage_users.py reset you@gmail.com        # asks for a new password
    python webapp/manage_users.py make-admin you@gmail.com
    python webapp/manage_users.py delete you@gmail.com
"""
from __future__ import annotations

import getpass
import sys

import auth
from werkzeug.security import generate_password_hash


def main(argv):
    if len(argv) < 2 or argv[1] not in {"list", "reset", "make-admin", "delete"}:
        print(__doc__)
        return 1
    cmd = argv[1]
    users = auth._load()
    if cmd == "list":
        if not users:
            print("No accounts yet.")
        for email, u in users.items():
            print(f"{email:40} {', '.join(u.get('roles', [])):12} {u.get('name') or ''}")
        return 0
    if len(argv) < 3:
        print("Give the account's email address.")
        return 1
    email = auth.normalise_email(argv[2])
    if email not in users:
        print(f"No account for {email}. Run 'list' to see accounts.")
        return 1
    if cmd == "reset":
        pw = getpass.getpass("New EpiNexus password (min 8 characters): ")
        if len(pw) < 8 or pw != getpass.getpass("Type it again: "):
            print("Passwords didn't match or were shorter than 8 characters. Nothing changed.")
            return 1
        users[email]["password_hash"] = generate_password_hash(pw, method="pbkdf2:sha256", salt_length=16)
        users[email]["provider"] = "password"
        print(f"Password updated for {email}.")
    elif cmd == "make-admin":
        users[email]["roles"] = ["user", "admin"]
        print(f"{email} can now sign in as admin.")
    elif cmd == "delete":
        del users[email]
        print(f"Deleted {email}.")
    with auth._lock:
        auth._save(users)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))

# Assignment Zero: Repository Setup

## Git repository

This repository was initialized locally with `git init`. The first commit added
`README.md`, and the working branch was named `main`. The GitHub remote is:

```text
git@github.com:PentaJustin/SHT_BME1322.git
```

The first push used `git push -u origin main`, which also set `origin/main` as
the upstream branch. Later changes can be sent with `git push`.

## SSH configuration

The first SSH test returned `Permission denied (publickey)`. The GitHub key on
this computer has a custom filename, so SSH did not try it automatically. The
following entry in the local `~/.ssh/config` tells SSH which key to use for
GitHub:

```sshconfig
Host github.com
  HostName github.com
  User git
  IdentityFile ~/.ssh/id_ed25519_GH_PJ
  IdentitiesOnly yes
```

`Host github.com` applies this entry to the repository's remote. `User git`
selects GitHub's SSH user, `IdentityFile` selects the local GitHub key, and
`IdentitiesOnly yes` limits authentication to that configured key. With this
entry, both `ssh -T git@github.com` and Git operations through `origin` use the
same key. The SSH test then reported successful authentication, and the push to
`main` succeeded.

The `assignment-zero` tag marks the commit containing this setup note.

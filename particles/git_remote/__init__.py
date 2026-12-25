# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""A store's belief history as a git remote.

``git clone particles::http://127.0.0.1:8100`` runs the ``git-remote-particles``
helper (:mod:`particles.git_remote.helper`), which reads the engine's history
feed and writes a ``git fast-import`` stream; :mod:`particles.git_remote.replay`
is the pure function from log rows to commits. Client layer: the helper reads
the engine over HTTP only and never imports the Engine.
"""

<!--
Copyright (c) 2026 Intel Corporation
SPDX-License-Identifier: Apache-2.0
-->
---
name: pr-comment
description: >-
  Drafts GitHub review replies and any text the user pastes into a pull request,
  so it can be copied verbatim. Use when the user asks for a reply to a review
  comment, a comment on a PR, or any text they will paste into GitHub.
---

# Draft a review reply

Anything the user pastes into GitHub (a review reply, a PR comment, a PR description)
is drafted here and copied by the user. Nothing is ever posted on their behalf.

## Rules

1. Put every draft the user will paste into GitHub inside a **fenced code snippet**
   using GitHub-flavored Markdown, in its own code block in this chat.
   The user copies it verbatim, so the snippet is the final text, not a draft to edit.
2. Reply to each review comment **separately**. One review comment gets one reply
   that addresses only that comment. Group the drafts with clear headers naming
   the comment each one answers; do not collapse them into one big answer.
3. Never paste anything into GitHub on the user's behalf - no posting comments,
   no creating PRs, no edits. Only the user posts.
4. Drafts stay in this chat for the user to review and approve before posting.

## Decide whether to apply a comment

Before drafting a reply, decide whether the comment is worth applying. Read the
code the comment points to, and the method docstrings that may already cover it.

- If the change is safe and improves the code, apply it, then say so in the reply.
- If the comment is based on a misreading of the code, or applying it would hurt
  clarity, do not apply it. Draft a reply that explains the trade-off with the
  specific reason from the code.

## Checklist

- [ ] Each review comment has its own reply, with a header naming the comment.
- [ ] Each draft is inside a fenced code snippet with GitHub-flavored Markdown.
- [ ] The drafts stay in this chat; nothing was posted to GitHub.

"""Export a Claude Code session transcript as a clean, redacted trajectory.

Keeps only the conversation: user messages (also those queued while the assistant was busy), assistant text,
tool calls (name and input), tool results and background-task notices, each with its original timestamp, plus
the compaction summary. Drops every metadata record (account, organisation,
credentials, API requests, bridge sessions, classifier data, file history) and the model's hidden reasoning blocks.

Redaction:
- e-mail addresses, access tokens and keys, claude.ai session links: replaced by placeholders
- a private term list (PRIVATE_TERMS file, one term per line, not published): a tool call whose input mentions
  a term is removed whole, together with its result. In tool results and texts, lines that mention a term are removed.
- the same file's terms are then searched for in the output (also with backslashes, quotes and '+' removed),
  and so are all values of the dropped account and credential fields: the export fails if any is found.

usage: python3 -I src/export_trajectory.py SESSION.jsonl PRIVATE_TERMS OUT.jsonl
"""
import json
import re
import sys

GENERIC = [
    (re.compile(r'[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}'), '[redacted email]'),
    (re.compile(r'\b(gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})'), '[redacted token]'),
    (re.compile(r'\bhf_[A-Za-z0-9]{20,}'), '[redacted token]'),
    (re.compile(r'\b(sk-[A-Za-z0-9_-]{20,}|AKIA[0-9A-Z]{16})'), '[redacted key]'),
    (re.compile(r'(?i)bearer\s+[A-Za-z0-9._-]{20,}'), 'Bearer [redacted]'),
    (re.compile(r'https://claude\.ai/code/[A-Za-z0-9_/-]+'), '[session link]'),
]
SECRET_KEYS = ['account', 'accountUuid', 'organizationUuid', 'ownerAccountUuid', 'ownerOrganizationUuid',
               'credential', 'bridgeSessionId', 'sessionId', 'session_id', 'sessions', 'session-owner']


def norm(s):
    return re.sub(r"[\\'\"+]", '', s.lower())


def mentions(s, terms):
    n = norm(s)
    return any(t in n for t in terms)


def generic(s):
    for rx, rep in GENERIC:
        s = rx.sub(rep, s)
    return s


def generic_obj(x):
    if isinstance(x, str):
        return generic(x)
    if isinstance(x, list):
        return [generic_obj(v) for v in x]
    if isinstance(x, dict):
        return {generic_obj(k): generic_obj(v) for k, v in x.items()}
    return x


def scrub_lines(s, terms, label):
    out = []
    for line in s.split('\n'):
        out.append(label if mentions(line, terms) else line)
    return generic('\n'.join(out))


def flat_strings(x):
    if isinstance(x, str):
        yield x
    elif isinstance(x, dict):
        for k, v in x.items():
            yield str(k)
            yield from flat_strings(v)
    elif isinstance(x, list):
        for v in x:
            yield from flat_strings(v)
    elif x is not None:
        yield str(x)


def result_text(c):
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        parts = []
        for b in c:
            if isinstance(b, dict) and b.get('type') == 'text':
                parts.append(b.get('text', ''))
            elif isinstance(b, dict):
                parts.append('[%s block]' % b.get('type'))
        return '\n'.join(parts)
    return json.dumps(c)


def main():
    src, termfile, dst = sys.argv[1:4]
    terms = [t.strip().lower() for t in open(termfile) if t.strip()]
    secrets = set()
    removed_ids = set()
    recs = []
    stats = {'thinking_blocks_dropped': 0, 'tool_calls_removed': 0, 'tool_results_removed': 0, 'lines_removed': 0}
    raw = [json.loads(l) for l in open(src, encoding='utf-8') if l.strip()]
    for o in raw:
        for k in SECRET_KEYS:
            if k in o:
                secrets.update(s for s in flat_strings(o[k]) if len(s) >= 8)
        if o.get('type') == 'session-owner':
            secrets.update(s for s in flat_strings(o) if len(s) >= 12 and re.search(r'\d', s))
    for o in raw:
        a = o.get('attachment')
        if o.get('type') == 'attachment' and isinstance(a, dict) and a.get('type') == 'queued_command':
            # messages that arrived while the assistant was busy: user prompts and background-task notices
            role = 'user' if a.get('commandMode') == 'prompt' else 'notification'
            t = a.get('prompt') if isinstance(a.get('prompt'), str) else result_text(a.get('prompt'))
            stats['lines_removed'] += sum(mentions(x, terms) for x in t.split('\n'))
            recs.append({'timestamp': o.get('timestamp'), 'role': role,
                         'text': scrub_lines(t, terms, '[line removed: private detail]')})
            continue
        if o.get('type') not in ('user', 'assistant'):
            continue
        m = o.get('message') or {}
        ts = o.get('timestamp')
        role = 'summary' if o.get('isCompactSummary') else m.get('role', o['type'])
        content = m.get('content')
        blocks = [{'type': 'text', 'text': content}] if isinstance(content, str) else (content or [])
        for b in blocks:
            if not isinstance(b, dict):
                continue
            bt = b.get('type')
            if bt in ('thinking', 'redacted_thinking'):
                stats['thinking_blocks_dropped'] += 1
            elif bt == 'text':
                t = b.get('text', '')
                n0 = sum(mentions(x, terms) for x in t.split('\n'))
                stats['lines_removed'] += n0
                recs.append({'timestamp': ts, 'role': role, 'text': scrub_lines(t, terms, '[line removed: private detail]')})
            elif bt == 'tool_use':
                inp = json.dumps(b.get('input'), ensure_ascii=False)
                if mentions(inp, terms):
                    removed_ids.add(b.get('id'))
                    stats['tool_calls_removed'] += 1
                    recs.append({'timestamp': ts, 'role': 'assistant', 'tool_use_id': b.get('id'), 'tool': b.get('name'),
                                 'input': '[removed: this call handled private data, e.g. the redaction of this file]'})
                else:
                    recs.append({'timestamp': ts, 'role': 'assistant', 'tool_use_id': b.get('id'), 'tool': b.get('name'),
                                 'input': generic_obj(b.get('input'))})
            elif bt == 'tool_result':
                tid = b.get('tool_use_id')
                txt = result_text(b.get('content'))
                if tid in removed_ids:
                    stats['tool_results_removed'] += 1
                    txt = '[removed: result of a removed call]'
                else:
                    stats['lines_removed'] += sum(mentions(x, terms) for x in txt.split('\n'))
                    txt = scrub_lines(txt, terms, '[line removed: unrelated process or private detail]')
                recs.append({'timestamp': ts, 'role': 'tool', 'tool_use_id': tid, 'is_error': bool(b.get('is_error')),
                             'content': txt})
            else:
                recs.append({'timestamp': ts, 'role': role, 'block': bt})
    order = sorted(secrets, key=len, reverse=True)

    def drop_ids(x):
        if isinstance(x, str):
            for sec in order:
                if sec in x:
                    x = x.replace(sec, '[redacted id]')
            return x
        if isinstance(x, list):
            return [drop_ids(v) for v in x]
        if isinstance(x, dict):
            return {drop_ids(k): drop_ids(v) for k, v in x.items()}
        return x
    recs = [drop_ids(r) for r in recs]
    # final checks, on the decoded strings
    strings = [x for r in recs for x in flat_strings(r)]
    bad = [t for t in terms if any(t in norm(x) for x in strings)]
    leaks = [sec for sec in secrets if any(sec in x for x in strings)]
    emails = [e for x in strings for e in re.findall(r'[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}', x)]
    out = '\n'.join(json.dumps(r, ensure_ascii=False) for r in recs) + '\n'
    if bad or leaks or emails:
        print(json.dumps({'ok': False, 'private_terms_found': len(bad), 'secret_values_found': len(leaks),
                          'emails_found': len(emails)}))
        sys.exit(1)
    open(dst, 'w', encoding='utf-8').write(out)
    ts = [r['timestamp'] for r in recs if r.get('timestamp')]
    print(json.dumps({'ok': True, 'records': len(recs), 'first': min(ts), 'last': max(ts),
                      'secret_values_checked': len(secrets), **stats}))


if __name__ == '__main__':
    main()

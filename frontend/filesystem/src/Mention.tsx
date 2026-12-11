import { useEffect, useId, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import { ApiError, basename, fileUrl, request, type Data, type Entry, type Page } from './state';

// The composer's @ picker: typing `@scan` in the chat input lists this
// conversation's files, and choosing one writes its @ token into the message.
// The server gives each file a message names to that message's analysis, so
// the token must name exactly the chosen file (sandbox/selection.py). The
// trigger and the keys follow juena-zotero's composer (packages/chat/src/turn.ts,
// ChatView.tsx).

const INPUT = '[data-testid="stChatInputTextArea"]';
const SHOWN = 8;
// One walk per opened list. These bound it for a large workspace.
const MAX_DEPTH = 4, MAX_REQUESTS = 25, MAX_FILES = 500;

type Token = { query: string; start: number; caret: number };

/** An `@` at the start or after whitespace, up to the caret, as in juena-zotero. */
export function mentionAt(text: string, caret: number): Token | null {
  const before = text.slice(0, caret);
  const match = /(^|\s)@([^\s@]{0,40})$/.exec(before);
  return match ? { query: match[2], start: before.length - match[2].length - 1, caret } : null;
}

const UPLOADS = '/workspace/uploads';

/**
 * The token that names `path` in a message, as the server reads it: `@name`
 * for a file directly in the uploads folder, otherwise `@/workspace/...`,
 * quoted when it contains whitespace. Null when no token can name it.
 */
export function mentionFor(path: string): string | null {
  if (!path.startsWith('/workspace/') || path.includes('"') || /[\u0000-\u001f]/.test(path)) return null;
  const slash = path.lastIndexOf('/');
  const token = path.slice(0, slash) === UPLOADS ? path.slice(slash + 1) : path;
  return /\s/.test(token) ? `@"${token}"` : `@${token}`;
}

/** What analysis accepts: a /workspace file with no hidden part, outside the history, that a token can name. */
const selectable = (path: string) => path.startsWith('/workspace/') && !path.startsWith('/workspace/conversation_history/')
  && !path.split('/').some(part => part.startsWith('.')) && mentionFor(path) !== null;
const folder = (path: string) => path.slice('/workspace/'.length, path.lastIndexOf('/') + 1) || 'workspace';

async function walk(data: Data, signal: AbortSignal): Promise<Entry[]> {
  const files: Entry[] = [];
  const queue: [string, number, number][] = [['/workspace', 0, 0]];
  for (let requests = 0; queue.length && requests < MAX_REQUESTS && files.length < MAX_FILES; requests++) {
    const [path, offset, depth] = queue.shift()!;
    const params = new URLSearchParams({ path, offset: String(offset) });
    const page: Page = await (await request(data, `${fileUrl(data)}?${params}`, { signal })).json();
    for (const entry of page.entries) {
      if (!selectable(entry.path)) continue;
      if (!entry.is_dir) files.push(entry);
      else if (depth < MAX_DEPTH) queue.push([entry.path, 0, depth + 1]);
    }
    if (page.next_offset != null) queue.push([path, page.next_offset, depth]);
  }
  return files.slice(0, MAX_FILES);
}

/** Replace `@query` and one following space with `text` and a space; keep the rest of the draft, with the caret after it. */
function replaceToken(token: Token, text: string) {
  const input = document.querySelector<HTMLTextAreaElement>(INPUT);
  if (!input || input.value.slice(token.start, token.caret) !== '@' + token.query) return;
  const end = token.caret + (/\s/.test(input.value.charAt(token.caret)) ? 1 : 0);
  input.focus();
  input.setRangeText(text + ' ', token.start, end, 'end');
  // The chat input is a React-controlled textarea: it updates its draft on this event.
  input.dispatchEvent(new Event('input', { bubbles: true }));
}

const STYLE = `
.juena-mention { position: fixed; z-index: 1000; box-sizing: border-box; max-height: 18rem; overflow-y: auto;
  padding: .25rem; border: 1px solid #e4e4e7; border-radius: .75rem; background: #fff; color: #31333f;
  box-shadow: 0 4px 16px rgb(20 15 10 / .12); font-size: .875rem; line-height: 1.4; }
.juena-mention-option { display: flex; gap: .5rem; align-items: baseline; padding: .375rem .5rem;
  border-radius: .5rem; cursor: pointer; }
.juena-mention-option[aria-selected="true"], .juena-mention-option:hover { background: #eff6ff; }
.juena-mention-folder { overflow: hidden; color: #71717a; font-size: .75rem; text-overflow: ellipsis; white-space: nowrap; }
.juena-mention-note { margin: 0; padding: .375rem .5rem; color: #71717a; }
.juena-mention-hint { margin: 0; padding: 0 .5rem .375rem; color: #71717a; font-size: .75rem; }
@media (forced-colors: active) { .juena-mention-option[aria-selected="true"] { outline: 2px solid Highlight; } }
`;

export function Mention({ data }: { data: Data }) {
  const enabled = !!data.composer?.enabled;
  const [token, setToken] = useState<Token | null>(null);
  const [files, setFiles] = useState<Entry[] | null>(null);
  const [note, setNote] = useState('');
  const [active, setActive] = useState(0);
  const listId = useId();
  const walking = useRef<AbortController | null>(null);
  const open = enabled && token !== null;

  const query = token?.query.toLowerCase() ?? '';
  const items = !open || !files ? [] : files
    .filter(entry => entry.path.slice('/workspace/'.length).toLowerCase().includes(query))
    .sort((a, b) => (b.modified_at ?? '').localeCompare(a.modified_at ?? ''))
    .slice(0, SHOWN);
  const current = Math.min(active, Math.max(items.length - 1, 0));

  const choose = (entry: Entry) => {
    const at = live.current.token;
    const text = mentionFor(entry.path);
    if (!at || !text) return;
    replaceToken(at, text);
    setToken(null);
  };
  const live = useRef({ open, items, current, token, choose });
  live.current = { open, items, current, token, choose };

  useEffect(() => {
    if (!document.getElementById('juena-mention-style')) {
      const style = document.createElement('style');
      style.id = 'juena-mention-style';
      style.textContent = STYLE;
      document.head.appendChild(style);
    }
    return () => { walking.current?.abort(); };
  }, []);

  useEffect(() => {
    if (!enabled) { setToken(null); return; }
    const input = (target: EventTarget | null) =>
      target instanceof HTMLTextAreaElement && target.matches(INPUT) ? target : null;
    const detect = (event: Event) => {
      const box = input(event.target);
      if (!box) return;
      const found = mentionAt(box.value, box.selectionStart ?? box.value.length);
      setToken(previous => previous && found && previous.query === found.query && previous.start === found.start
        && previous.caret === found.caret ? previous : found);
    };
    const stop = (event: Event) => { event.preventDefault(); event.stopPropagation(); };
    // Capture phase: these run before the chat input's own handler, which sends on Enter.
    const keydown = (event: KeyboardEvent) => {
      const { open, items, current, choose } = live.current;
      if (!open || !input(event.target) || event.isComposing || event.keyCode === 229) return;
      if (event.key === 'Escape') { stop(event); setToken(null); return; }
      // While the list is open, Enter never sends: it chooses, or waits while
      // files are listed. Escape closes the list; then Enter sends as usual.
      if (event.key === 'Enter' && !items.length) { stop(event); return; }
      if (!items.length) return;
      if (event.key === 'ArrowDown' || event.key === 'ArrowUp') {
        stop(event);
        setActive((current + (event.key === 'ArrowDown' ? 1 : items.length - 1)) % items.length);
      } else if (event.key === 'Enter' || event.key === 'Tab') {
        stop(event);
        choose(items[current]);
      }
    };
    const keyup = (event: KeyboardEvent) => {
      if (['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(event.key)) detect(event);
    };
    const blur = (event: FocusEvent) => { if (input(event.target)) setToken(null); };
    document.addEventListener('keydown', keydown, true);
    document.addEventListener('keyup', keyup, true);
    document.addEventListener('input', detect, true);
    document.addEventListener('click', detect, true);
    document.addEventListener('focusout', blur, true);
    return () => {
      document.removeEventListener('keydown', keydown, true);
      document.removeEventListener('keyup', keyup, true);
      document.removeEventListener('input', detect, true);
      document.removeEventListener('click', detect, true);
      document.removeEventListener('focusout', blur, true);
    };
  }, [enabled]);

  // List the files once each time the list opens.
  useEffect(() => {
    if (!open) {
      walking.current?.abort(); walking.current = null;
      setFiles(null); setNote('');
      return;
    }
    if (walking.current) return;
    const controller = new AbortController();
    walking.current = controller;
    walk(data, controller.signal).then(found => {
      if (!controller.signal.aborted) setFiles(found);
    }).catch(error => {
      if (controller.signal.aborted) return;
      setFiles([]);
      setNote(error instanceof ApiError && error.code === 'conversation_not_found' ? 'No files in this conversation yet.'
        : error instanceof ApiError && error.status === 401 ? 'Your session expired. Sign in again.'
          : 'Could not list this conversation’s files.');
    });
  }, [open]);

  useEffect(() => setActive(0), [token?.query, files]);

  // The chat input is rebuilt when a response starts or ends, so these are set
  // again on every render rather than once.
  useEffect(() => {
    const box = document.querySelector<HTMLTextAreaElement>(INPUT);
    if (!box) return;
    if (open && items.length) {
      box.setAttribute('aria-controls', listId);
      box.setAttribute('aria-autocomplete', 'list');
      box.setAttribute('aria-activedescendant', `${listId}-${current}`);
    } else {
      for (const name of ['aria-controls', 'aria-autocomplete', 'aria-activedescendant']) box.removeAttribute(name);
    }
  });

  if (!open) return null;
  const box = document.querySelector<HTMLTextAreaElement>(INPUT);
  if (!box) return null;
  const anchor = (box.closest('[data-testid="stChatInput"]') ?? box).getBoundingClientRect();
  const empty = files === null ? 'Listing files…'
    : files.length === 0 ? 'No files in this conversation yet.' : `No file matches “${token!.query}”.`;
  return createPortal(
    <div className="juena-mention" style={{ left: anchor.left, bottom: window.innerHeight - anchor.top + 6, width: anchor.width }}>
      {items.length > 0 && <div role="listbox" id={listId} aria-label="Conversation files">
        {items.map((entry, index) => <div role="option" id={`${listId}-${index}`} key={entry.path}
          aria-selected={index === current} className="juena-mention-option" title={entry.path}
          onMouseDown={event => event.preventDefault()} onClick={() => choose(entry)}>
          <span>{basename(entry.path)}</span><span className="juena-mention-folder">{folder(entry.path)}</span>
        </div>)}
      </div>}
      {(note || !items.length) && <p className="juena-mention-note" role="status">{note || empty}</p>}
      {!items.length && <p className="juena-mention-hint">Esc closes this list.</p>}
    </div>,
    document.body,
  );
}

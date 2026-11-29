/**
 * StemForge — Library panel
 *
 * Every finished separation / MIDI extraction is saved on disk automatically.
 * This panel lists those entries so they can be restored into the session
 * (no need to separate or extract again), renamed, or deleted.
 */

import { appState, api, el, formatTime } from '../app.js';
import { showLoadedFile } from './loader.js';
import { showStemResults } from './separate.js';
import { showMidiResults } from './midi.js';
import { transportStop } from './audio-player.js';

let overlay = null;

function formatBytes(n) {
  if (!n) return '0 MB';
  const mb = n / (1024 * 1024);
  return mb >= 1024 ? `${(mb / 1024).toFixed(1)} GB` : `${mb.toFixed(0)} MB`;
}

function formatDate(ts) {
  if (!ts) return '';
  return new Date(ts * 1000).toLocaleString([], {
    month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit',
  });
}

function clear(node) {
  while (node && node.firstChild) node.removeChild(node.firstChild);
}

export function initLibrary() {
  const btn = document.getElementById('library-btn');
  if (!btn) return;
  btn.addEventListener('click', openLibrary);
}

function closeLibrary() {
  if (overlay) overlay.remove();
  overlay = null;
}

async function openLibrary() {
  if (overlay) return;
  const listEl = el('div', { className: 'lib-list' });
  const statusEl = el('div', { className: 'lib-status text-dim' });

  const saveBtn = el('button', {
    className: 'btn btn-sm',
    title: 'Save the stems and MIDI currently in this session',
    onClick: async () => {
      try {
        statusEl.textContent = 'Saving...';
        await api('/library/save-current', { method: 'POST', body: JSON.stringify({}) });
        await refresh();
      } catch (err) {
        statusEl.textContent = `Could not save: ${err.message}`;
      }
    },
  }, 'Save current session');

  const recoverBtn = el('button', {
    className: 'btn btn-sm',
    title: 'Rescue stems that are still on disk from an earlier separation (e.g. after a crash)',
    onClick: async () => {
      try {
        statusEl.textContent = 'Looking for stems on disk...';
        await api('/library/import-existing', { method: 'POST' });
        await refresh();
      } catch (err) {
        statusEl.textContent = `Nothing recovered: ${err.message}`;
      }
    },
  }, 'Recover stems on disk');

  const closeBtn = el('button', { className: 'btn btn-sm', onClick: closeLibrary }, 'Close');

  const panel = el('div', { className: 'lib-panel' },
    el('div', { className: 'lib-header' },
      el('h2', {}, 'Library'),
      el('div', { className: 'lib-actions' }, saveBtn, recoverBtn, closeBtn),
    ),
    el('p', { className: 'text-dim lib-hint' },
      'Finished separations and MIDI are saved here automatically. Restore one to keep working without redoing it.'),
    statusEl,
    listEl,
  );
  overlay = el('div', {
    className: 'lib-overlay',
    onClick: (e) => { if (e.target === overlay) closeLibrary(); },
  }, panel);
  document.body.appendChild(overlay);

  async function refresh() {
    try {
      const { entries } = await api('/library');
      statusEl.textContent = entries.length ? '' : 'Nothing saved yet. New separations appear here automatically.';
      clear(listEl);
      for (const entry of entries) listEl.appendChild(buildRow(entry, refresh, statusEl));
    } catch (err) {
      statusEl.textContent = `Could not load the library: ${err.message}`;
    }
  }
  await refresh();
}

function buildRow(entry, refresh, statusEl) {
  const chips = (labels, cls) => labels.map(l => el('span', { className: `lib-chip ${cls}` }, l));

  const restoreBtn = el('button', {
    className: 'btn btn-sm btn-primary',
    onClick: async () => {
      try {
        statusEl.textContent = 'Restoring...';
        const res = await api(`/library/${entry.id}/restore`, { method: 'POST' });
        applyRestore(res);
        closeLibrary();
      } catch (err) {
        statusEl.textContent = `Restore failed: ${err.message}`;
      }
    },
  }, 'Restore');

  const renameBtn = el('button', {
    className: 'btn btn-sm',
    onClick: async () => {
      const title = prompt('Rename this entry:', entry.title);
      if (!title || !title.trim()) return;
      try {
        await api(`/library/${entry.id}/rename`, { method: 'POST', body: JSON.stringify({ title }) });
        await refresh();
      } catch (err) {
        statusEl.textContent = `Rename failed: ${err.message}`;
      }
    },
  }, 'Rename');

  const deleteBtn = el('button', {
    className: 'btn btn-sm btn-danger',
    onClick: async () => {
      if (!confirm(`Delete "${entry.title}" and its saved stems and MIDI (${formatBytes(entry.size_bytes)})? This cannot be undone.`)) return;
      try {
        await api(`/library/${entry.id}`, { method: 'DELETE' });
        await refresh();
      } catch (err) {
        statusEl.textContent = `Delete failed: ${err.message}`;
      }
    },
  }, 'Delete');

  return el('div', { className: 'lib-row' },
    el('div', { className: 'lib-row-main' },
      el('div', { className: 'lib-title' }, entry.title),
      el('div', { className: 'lib-meta text-dim' },
        [formatDate(entry.updated || entry.created),
          entry.duration ? formatTime(entry.duration) : '',
          formatBytes(entry.size_bytes)].filter(Boolean).join('  ·  ')),
      el('div', { className: 'lib-chips' },
        ...chips(entry.stems, 'lib-chip-stem'),
        ...chips(entry.midi_labels.map(l => `${l}.mid`), 'lib-chip-midi'),
      ),
    ),
    el('div', { className: 'lib-row-actions' }, restoreBtn, renameBtn, deleteBtn),
  );
}

/** Show a restored library entry exactly as if it had just been produced. */
function applyRestore(res) {
  try { transportStop(); } catch { /* transport may not be loaded yet */ }

  clear(document.getElementById('sep-results'));
  clear(document.getElementById('midi-results'));
  appState.midiLabels = [];
  appState.midiHasMerged = false;

  if (res.audio_info && res.audio_info.path) showLoadedFile(res.audio_info);
  showStemResults(res.stem_paths);
  if (res.midi) showMidiResults(res.midi);

  const tab = document.querySelector(`.tab-btn[data-tab="${res.midi ? 'midi' : 'separate'}"]`);
  if (tab) tab.click();
}

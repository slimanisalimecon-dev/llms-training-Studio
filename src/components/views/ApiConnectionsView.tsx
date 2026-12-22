import React, { useState } from 'react';
import { KeyRound, Trash2 } from 'lucide-react';
import type { ApiConnection } from '../../types';

interface ApiConnectionsViewProps {
  connections: ApiConnection[];
  onRefresh: () => void;
}

export const ApiConnectionsView: React.FC<ApiConnectionsViewProps> = ({
  connections,
  onRefresh,
}) => {
  const [editingId, setEditingId] = useState<string | null>(null);
  const [secretInput, setSecretInput] = useState('');
  const [endpointInput, setEndpointInput] = useState('');
  const [busy, setBusy] = useState(false);

  async function saveConnection(e: React.FormEvent, id: string) {
    e.preventDefault();
    setBusy(true);
    await fetch('/api/connections', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        id,
        secret: secretInput,
        endpoint: endpointInput,
      }),
    });
    setSecretInput('');
    setEndpointInput('');
    setEditingId(null);
    setBusy(false);
    onRefresh();
  }

  async function disconnect(id: string) {
    await fetch(`/api/connections/${id}`, { method: 'DELETE' });
    onRefresh();
  }

  return (
    <div className="max-w-5xl mx-auto space-y-5">
      <div>
        <h1 className="text-xl font-display font-bold text-slate-900 dark:text-white">
          API Connections
        </h1>
        <p className="text-xs text-slate-500 dark:text-slate-400 mt-1">
          Optional provider credentials stored encrypted on the server and never returned in plaintext. Free-first Colab/Kaggle workflows require zero paid keys.
        </p>
      </div>

      <div className="space-y-3">
        {connections.map((c) => (
          <div
            key={c.id}
            className="p-5 rounded-lg bg-white dark:bg-[#12151d] border border-slate-200 dark:border-white/[0.08] space-y-3"
          >
            <div className="flex flex-wrap items-start justify-between gap-3">
              <div>
                <div className="flex items-center gap-2 text-sm font-semibold">
                  <KeyRound className="w-4 h-4 text-emerald-500" />
                  <span>{c.label}</span>
                </div>
                <div className="text-[11px] text-slate-500 mt-1">
                  Status: <strong className={c.status === 'Verified' || c.status === 'Connected' ? 'text-emerald-500' : 'text-slate-400'}>{c.status}</strong> · Secret: <span className="font-mono">{c.maskedSecret}</span>
                </div>
                {c.notes && <div className="text-[11px] text-slate-500 mt-0.5">{c.notes}</div>}
              </div>
              <div className="flex items-center gap-2">
                <button
                  onClick={() => {
                    setEditingId(editingId === c.id ? null : c.id);
                    setEndpointInput(c.endpoint || '');
                    setSecretInput('');
                  }}
                  className="px-3 py-1.5 rounded-md border border-slate-200 dark:border-white/[0.12] text-xs font-medium hover:bg-slate-100 dark:hover:bg-white/[0.06]"
                >
                  {editingId === c.id ? 'Close' : 'Configure'}
                </button>
                {c.status !== 'Not Configured' && (
                  <button
                    onClick={() => disconnect(c.id)}
                    className="p-1.5 text-slate-400 hover:text-rose-500"
                    title="Disconnect and revoke"
                  >
                    <Trash2 className="w-4 h-4" />
                  </button>
                )}
              </div>
            </div>

            {editingId === c.id && (
              <form
                onSubmit={(e) => saveConnection(e, c.id)}
                className="pt-3 border-t border-slate-200 dark:border-white/[0.06] grid grid-cols-1 md:grid-cols-3 gap-3 text-xs"
              >
                <input
                  value={endpointInput}
                  onChange={(e) => setEndpointInput(e.target.value)}
                  placeholder="API Endpoint"
                  className="px-3 py-2 font-mono rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]"
                />
                <input
                  type="password"
                  value={secretInput}
                  onChange={(e) => setSecretInput(e.target.value)}
                  placeholder="Paste token / API key"
                  className="px-3 py-2 font-mono rounded bg-slate-50 dark:bg-[#171b24] border border-slate-200 dark:border-white/[0.08]"
                />
                <button
                  type="submit"
                  disabled={busy}
                  className="px-4 py-2 rounded bg-emerald-600 text-white font-medium disabled:opacity-50"
                >
                  {busy ? 'Saving...' : 'Encrypt & Save'}
                </button>
              </form>
            )}
          </div>
        ))}
      </div>
    </div>
  );
};

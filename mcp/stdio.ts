#!/usr/bin/env node
import readline from 'node:readline';
import { handleMcpJsonRpc, MCP_SERVER_INFO, type JsonRpcRequest } from '../server/mcpServer.ts';

process.stderr.write(
  `[MCP] ${MCP_SERVER_INFO.title} v${MCP_SERVER_INFO.version} (${MCP_SERVER_INFO.slogan}) — Developed by ${MCP_SERVER_INFO.author} [stdio ready]\n`
);

const rl = readline.createInterface({
  input: process.stdin,
  crlfDelay: Infinity,
});

rl.on('line', async (line) => {
  const trimmed = line.trim();
  if (!trimmed) return;
  try {
    const parsed = JSON.parse(trimmed) as JsonRpcRequest | JsonRpcRequest[];
    if (Array.isArray(parsed)) {
      const responses = (await Promise.all(parsed.map((item) => handleMcpJsonRpc(item)))).filter(Boolean);
      if (responses.length > 0) {
        process.stdout.write(`${JSON.stringify(responses)}\n`);
      }
      return;
    }
    const response = await handleMcpJsonRpc(parsed);
    if (response) {
      process.stdout.write(`${JSON.stringify(response)}\n`);
    }
  } catch (err) {
    const errorReply = {
      jsonrpc: '2.0',
      id: null,
      error: {
        code: -32700,
        message: err instanceof Error ? err.message : 'Parse error',
      },
    };
    process.stdout.write(`${JSON.stringify(errorReply)}\n`);
  }
});

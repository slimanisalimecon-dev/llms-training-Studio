import type { Server as HttpServer } from 'node:http';
import { WebSocket, WebSocketServer } from 'ws';

export interface TrainingWsEvent {
  job_id: string;
  event:
    | 'job_created'
    | 'state_changed'
    | 'training_progress'
    | 'notebook_generated'
    | 'artifact_imported'
    | 'job_cancelled';
  step: number;
  total_steps: number;
  loss?: number;
  learning_rate?: number;
  status: string;
  gpu_utilization: string;
  gpu_memory: string;
  timestamp: string;
}

let wss: WebSocketServer | null = null;

export function attachTrainingWebSocket(server: HttpServer): void {
  if (wss) return;
  wss = new WebSocketServer({ server, path: '/ws/training' });

  wss.on('connection', (socket) => {
    socket.send(
      JSON.stringify({
        event: 'connected',
        message: 'Connected to Unsloth Cloud Studio training event stream.',
        gpu_telemetry: 'Not available',
        timestamp: new Date().toISOString(),
      })
    );
  });
}

export function broadcastTrainingEvent(event: TrainingWsEvent): void {
  if (!wss) return;
  const payload = JSON.stringify(event);
  for (const client of wss.clients) {
    if (client.readyState === WebSocket.OPEN) {
      client.send(payload);
    }
  }
}

export function getConnectedClientsCount(): number {
  if (!wss) return 0;
  let count = 0;
  for (const c of wss.clients) {
    if (c.readyState === WebSocket.OPEN) count++;
  }
  return count;
}

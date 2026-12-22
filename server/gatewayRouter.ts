import { Router, type NextFunction, type Request, type Response } from 'express';
import { verifyGatewayApiKey } from './hostingEngine.ts';
import { loadDb, saveDb } from './store.ts';
import type { GatewayApiKey, HostedDeployment } from '../src/types.ts';

export const gatewayRouter = Router();

interface AuthedRequest extends Request {
  apiKeyRecord?: GatewayApiKey;
}

const keyBuckets = new Map<string, { count: number; resetAt: number }>();

function authenticateGateway(req: AuthedRequest, res: Response, next: NextFunction) {
  const authHeader = req.headers.authorization || '';
  const token = authHeader.startsWith('Bearer ') ? authHeader.slice(7).trim() : '';
  if (!token || !token.startsWith('ucs_live_')) {
    res.status(401).json({
      error: { message: 'Missing or invalid platform API key (expected Bearer ucs_live_...). Never pass your Hugging Face token here.', type: 'authentication_error' },
    });
    return;
  }

  const db = loadDb();
  const keys = db.gatewayApiKeys || [];
  const matched = keys.find((k) => !k.revoked && verifyGatewayApiKey(token, k.keyHash));
  if (!matched) {
    res.status(401).json({ error: { message: 'API key revoked or unrecognized.', type: 'authentication_error' } });
    return;
  }

  // Per-key rate limit
  const now = Date.now();
  const b = keyBuckets.get(matched.id);
  if (!b || b.resetAt <= now) {
    keyBuckets.set(matched.id, { count: 1, resetAt: now + 60_000 });
  } else if (b.count >= matched.rateLimitRpm) {
    res.status(429).json({ error: { message: `Rate limit exceeded (${matched.rateLimitRpm} RPM).`, type: 'rate_limit_error' } });
    return;
  } else {
    b.count += 1;
  }

  req.apiKeyRecord = matched;
  next();
}

gatewayRouter.use(authenticateGateway);

gatewayRouter.get('/models', (req: AuthedRequest, res: Response) => {
  const db = loadDb();
  const key = req.apiKeyRecord!;
  const deployments = (db.hostedDeployments || []).filter(
    (d) =>
      d.lifecycleState === 'READY' &&
      (key.allowedModelIds.length === 0 || key.allowedModelIds.includes(d.modelId) || key.allowedModelIds.includes(d.modelName))
  );
  res.json({
    object: 'list',
    data: deployments.map((d) => ({
      id: d.modelName,
      object: 'model',
      owned_by: `unsloth-cloud-studio:${d.engine}`,
      deployment_mode: d.mode,
    })),
  });
});

async function proxyOpenAICompletion(req: AuthedRequest, res: Response, pathSuffix: string) {
  const db = loadDb();
  const key = req.apiKeyRecord!;
  const requestedModel = String(req.body?.model || '');
  const allowed =
    key.allowedModelIds.length === 0 ||
    key.allowedModelIds.includes(requestedModel);
  if (!allowed) {
    res.status(403).json({
      error: { message: `API key is not authorized for model "${requestedModel}".`, type: 'permission_error' },
    });
    return;
  }

  const dep: HostedDeployment | undefined = (db.hostedDeployments || []).find(
    (d) =>
      d.lifecycleState === 'READY' &&
      (d.modelName === requestedModel || d.modelId === requestedModel)
  );
  if (!dep) {
    res.status(503).json({
      error: {
        message: `No READY deployment found for model "${requestedModel}". Create a deployment and pass its real health check first.`,
        type: 'service_unavailable',
      },
    });
    return;
  }

  const base = dep.endpointUrl.replace(/\/chat\/completions$/, '').replace(/\/$/, '');
  const upstreamUrl = base.endsWith('/v1') ? `${base}${pathSuffix}` : `${base}/v1${pathSuffix}`;

  try {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 30000);
    const upstream = await fetch(upstreamUrl, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(req.body),
      signal: controller.signal,
    });
    clearTimeout(timer);
    const now = new Date().toISOString();
    key.requestsCount += 1;
    key.lastUsedAt = now;
    dep.apiCallsCount += 1;
    saveDb(db);
    const text = await upstream.text();
    res.status(upstream.status).type(upstream.headers.get('content-type') || 'application/json').send(text);
  } catch (err) {
    res.status(502).json({
      error: {
        message: err instanceof Error ? err.message : 'Upstream model runtime unreachable.',
        type: 'bad_gateway',
      },
    });
  }
}

gatewayRouter.post('/chat/completions', (req: AuthedRequest, res: Response) => {
  proxyOpenAICompletion(req, res, '/chat/completions');
});

gatewayRouter.post('/completions', (req: AuthedRequest, res: Response) => {
  proxyOpenAICompletion(req, res, '/completions');
});

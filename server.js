import http from 'http';
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

// Simple .env parser (Native Node, zero dependencies)
function loadEnv() {
  const envPath = path.join(__dirname, '.env');
  if (fs.existsSync(envPath)) {
    const lines = fs.readFileSync(envPath, 'utf8').split('\n');
    for (const line of lines) {
      const trimmed = line.trim();
      if (!trimmed || trimmed.startsWith('#')) continue;
      const idx = trimmed.indexOf('=');
      if (idx !== -1) {
        const key = trimmed.substring(0, idx).trim();
        const val = trimmed.substring(idx + 1).trim();
        if (!process.env[key]) process.env[key] = val;
      }
    }
  }
}
loadEnv();

const PORT = parseInt(process.env.PORT || '4000', 10);
const GEMINI_API_KEY = process.env.GEMINI_API_KEY || '';
const GROQ_API_KEY = process.env.GROQ_API_KEY || '';
const OPENROUTER_API_KEY = process.env.OPENROUTER_API_KEY || '';
const SONA_CORE_URL = process.env.SONA_CORE_URL || 'http://localhost:3000';

// MIME types for static asset serving
const MIME_TYPES = {
  '.html': 'text/html',
  '.css': 'text/css',
  '.js': 'application/javascript',
  '.json': 'application/json',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.svg': 'image/svg+xml',
  '.ico': 'image/x-icon'
};

/**
 * Call Groq Vision API (Llama 3.2 Vision)
 */
async function callGroqVision(base64Data, promptText) {
  if (!GROQ_API_KEY) throw new Error('GROQ_API_KEY not configured');

  const imageUrl = base64Data.startsWith('data:') ? base64Data : `data:image/jpeg;base64,${base64Data}`;

  const res = await fetch('https://api.groq.com/openai/v1/chat/completions', {
    method: 'POST',
    headers: {
      'Authorization': `Bearer ${GROQ_API_KEY}`,
      'Content-Type': 'application/json'
    },
    body: JSON.stringify({
      model: 'llama-3.2-11b-vision-preview',
      messages: [
        {
          role: 'user',
          content: [
            { type: 'text', text: promptText },
            { type: 'image_url', image_url: { url: imageUrl } }
          ]
        }
      ],
      temperature: 0.3,
      max_tokens: 1500
    })
  });

  if (!res.ok) {
    const errText = await res.text();
    throw new Error(`Groq Vision Error [${res.status}]: ${errText}`);
  }

  const data = await res.json();
  return data.choices?.[0]?.message?.content || 'No description returned.';
}

/**
 * Call Google Gemini Vision Direct (Primary Vision Engine)
 */
async function callGeminiVision(base64Data, promptText, modelName = 'gemini-1.5-flash-8b') {
  if (!GEMINI_API_KEY) throw new Error('GEMINI_API_KEY not configured');

  const pureBase64 = base64Data.replace(/^data:image\/[a-z]+;base64,/, '');

  const url = `https://generativelanguage.googleapis.com/v1beta/models/${modelName}:generateContent?key=${GEMINI_API_KEY}`;
  const res = await fetch(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      contents: [
        {
          parts: [
            { text: promptText },
            {
              inlineData: {
                mimeType: 'image/jpeg',
                data: pureBase64
              }
            }
          ]
        }
      ],
      generationConfig: {
        temperature: 0.2,
        maxOutputTokens: 200
      }
    })
  });

  if (!res.ok) {
    const errText = await res.text();
    throw new Error(`Gemini Vision (${modelName}) Error [${res.status}]: ${errText}`);
  }

  const data = await res.json();
  return data?.candidates?.[0]?.content?.parts?.[0]?.text || 'No description returned.';
}

/**
 * Call OpenRouter Vision API (Fallback)
 */
async function callOpenRouterVision(base64Data, promptText, modelName = 'qwen/qwen-2.5-vl-72b-instruct:free') {
  if (!OPENROUTER_API_KEY) throw new Error('OPENROUTER_API_KEY not configured');

  const imageUrl = base64Data.startsWith('data:') ? base64Data : `data:image/jpeg;base64,${base64Data}`;

  const res = await fetch('https://openrouter.ai/api/v1/chat/completions', {
    method: 'POST',
    headers: {
      'Authorization': `Bearer ${OPENROUTER_API_KEY}`,
      'Content-Type': 'application/json',
      'HTTP-Referer': 'http://localhost:4000',
      'X-Title': 'V.I.S.O.R.'
    },
    body: JSON.stringify({
      model: modelName,
      messages: [
        {
          role: 'user',
          content: [
            { type: 'text', text: promptText },
            { type: 'image_url', image_url: { url: imageUrl } }
          ]
        }
      ],
      max_tokens: 1500
    })
  });

  if (!res.ok) {
    const errText = await res.text();
    throw new Error(`OpenRouter Vision (${modelName}) Error [${res.status}]: ${errText}`);
  }

  const data = await res.json();
  return data.choices?.[0]?.message?.content || 'No description returned.';
}

/**
 * Multi-Provider Vision Cascade with Automatic Failover
 */
async function analyzeImageWithCascade(base64Data, promptText) {
  const attempts = [
    { name: 'Gemini 1.5 Flash 8B (Ultra-Light)', fn: () => callGeminiVision(base64Data, promptText, 'gemini-1.5-flash-8b') },
    { name: 'Gemini 2.0 Flash (Fast)', fn: () => callGeminiVision(base64Data, promptText, 'gemini-2.0-flash') },
    { name: 'Gemini 1.5 Flash', fn: () => callGeminiVision(base64Data, promptText, 'gemini-1.5-flash') },
    { name: 'Gemini 3.8 Flash', fn: () => callGeminiVision(base64Data, promptText, 'gemini-3.8-flash') },
    { name: 'OpenRouter Qwen 2.5 VL (Free)', fn: () => callOpenRouterVision(base64Data, promptText, 'qwen/qwen-2.5-vl-72b-instruct:free') },
    { name: 'OpenRouter Llama 3.2 Vision (Free)', fn: () => callOpenRouterVision(base64Data, promptText, 'meta-llama/llama-3.2-11b-vision-instruct:free') }
  ];

  let lastError = null;
  for (const attempt of attempts) {
    try {
      console.log(`👁️ [V.I.S.O.R.] Scanning frame via ${attempt.name}...`);
      const result = await attempt.fn();
      return { text: result, provider: attempt.name };
    } catch (err) {
      console.warn(`[V.I.S.O.R.] ${attempt.name} failed (${err.message}). Trying fallback...`);
      lastError = err;
    }
  }

  throw new Error(`All vision providers failed: ${lastError?.message}`);
}

// HTTP Server
const server = http.createServer(async (req, res) => {
  // CORS Headers
  res.setHeader('Access-Control-Allow-Origin', '*');
  res.setHeader('Access-Control-Allow-Methods', 'GET, POST, OPTIONS');
  res.setHeader('Access-Control-Allow-Headers', 'Content-Type');

  if (req.method === 'OPTIONS') {
    res.writeHead(200);
    res.end();
    return;
  }

  // 1. Vision Analysis API Endpoint
  if (req.method === 'POST' && req.url === '/api/analyze') {
    let body = '';
    req.on('data', chunk => { body += chunk; });
    req.on('end', async () => {
      try {
        const payload = JSON.parse(body || '{}');
        const { imageBase64, mode = 'tactical', userPrompt = '' } = payload;

        if (!imageBase64) {
          res.writeHead(400, { 'Content-Type': 'application/json' });
          res.end(JSON.stringify({ error: 'Missing imageBase64 data' }));
          return;
        }

        // Ultra-concise, fast prompts for low latency
        let systemPrompt = '';
        if (mode === 'sketch') {
          systemPrompt = `Kamu adalah V.I.S.O.R., asisten visual untuk Sir Bryant.
Tugas: Baca tulisan/sketsa di gambar ini secara singkat & padat (maksimal 3-4 baris).
Format:
- Ringkasan: [1 kalimat jelas]
- Teks/Poin: [Poin-poin penting terbaca]`;
        } else if (mode === 'presence') {
          systemPrompt = `Kamu adalah V.I.S.O.R., asisten visual untuk Sir Bryant.
Tugas: Sapa Sir Bryant dan konfirmasi gestur/kehadiran secara ramah & singkat (maksimal 2 baris).`;
        } else {
          systemPrompt = `Kamu adalah V.I.S.O.R., asisten visual untuk Sir Bryant.
Tugas: Jelaskan objek atau layar di gambar ini secara singkat, padat, dan to the point (maksimal 3 baris).
Format:
- Objek: [Nama benda/layar]
- Detail: [Merk/teks/detail penting]`;
        }

        const finalPrompt = userPrompt ? `${systemPrompt}\n\nInstruksi Khusus dari Sir Bryant: "${userPrompt}"` : systemPrompt;

        const startTime = Date.now();
        const { text, provider } = await analyzeImageWithCascade(imageBase64, finalPrompt);
        const latencyMs = Date.now() - startTime;

        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({
          success: true,
          result: text,
          provider,
          latencyMs,
          timestamp: new Date().toISOString()
        }));
      } catch (err) {
        console.error('Vision Analysis Handler Error:', err);
        res.writeHead(500, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ error: err.message }));
      }
    });
    return;
  }

  // 2. Dispatch to Sona Core Bridge
  if (req.method === 'POST' && req.url === '/api/dispatch-sona') {
    let body = '';
    req.on('data', chunk => { body += chunk; });
    req.on('end', async () => {
      try {
        const payload = JSON.parse(body || '{}');
        const sonaRes = await fetch(`${SONA_CORE_URL}/api/chat`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            message: `[V.I.S.O.R. OPTICAL DISPATCH] Sir Bryant menunjukkan objek/kertas ke kamera:\n\n${payload.visionText || ''}`
          })
        });

        const sonaData = await sonaRes.json();
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ success: true, sonaReply: sonaData.reply }));
      } catch (err) {
        res.writeHead(500, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ error: `Gagal menghubungkan ke Sona di port 3000: ${err.message}` }));
      }
    });
    return;
  }

  // 3. Static File Server (Serving public/ directory)
  let filePath = path.join(__dirname, 'public', req.url === '/' ? 'index.html' : req.url);
  const ext = path.extname(filePath).toLowerCase();
  const contentType = MIME_TYPES[ext] || 'application/octet-stream';

  fs.readFile(filePath, (err, content) => {
    if (err) {
      if (err.code === 'ENOENT') {
        res.writeHead(404, { 'Content-Type': 'text/plain' });
        res.end('404 V.I.S.O.R. Asset Not Found');
      } else {
        res.writeHead(500, { 'Content-Type': 'text/plain' });
        res.end('500 Server Error');
      }
    } else {
      res.writeHead(200, { 'Content-Type': contentType });
      res.end(content);
    }
  });
});

server.listen(PORT, () => {
  console.log(`\n======================================================`);
  console.log(`🕶️  V.I.S.O.R. (Visual Intelligence & Spatial Recon)`);
  console.log(`📡  HUD Viewport Live at: http://localhost:${PORT}`);
  console.log(`🔗  Sona Core Target: ${SONA_CORE_URL}`);
  console.log(`======================================================\n`);
});


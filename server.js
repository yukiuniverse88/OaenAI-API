import express from 'express';
import dotenv from 'dotenv';
import OpenAI from 'openai';
import path from 'path';
import { fileURLToPath } from 'url';

dotenv.config();

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const app = express();
const port = process.env.PORT || 3000;

if (!process.env.OPENAI_API_KEY) {
  console.warn('OPENAI_API_KEY が未設定です。.env を確認してください。');
}

const client = new OpenAI({
  apiKey: process.env.OPENAI_API_KEY,
});

app.use(express.json({ limit: '30mb' }));
app.use(express.static(path.join(__dirname, 'public')));

app.get('/api/health', (_req, res) => {
  res.json({ ok: true });
});

function clamp(value, min, max, fallback) {
  const num = Number(value);
  if (!Number.isFinite(num)) return fallback;
  return Math.min(max, Math.max(min, Math.floor(num)));
}

function normalizeModel(model) {
  const allowed = new Set(['gpt-5.1', 'gpt-5.3', 'gpt-5.4']);
  return allowed.has(model) ? model : 'gpt-5.1';
}

function convertMessage(message) {
  const role = message?.role === 'assistant' ? 'assistant' : 'user';
  const images = Array.isArray(message?.imgs)
    ? message.imgs
    : message?.img
      ? [message.img]
      : [];

  const content = [];

  if (message?.content) {
    content.push({
      type: 'input_text',
      text: String(message.content),
    });
  }

  for (const image of images) {
    if (!image?.d) continue;
    content.push({
      type: 'input_image',
      image_url: `data:${image.t || 'image/jpeg'};base64,${image.d}`,
      detail: 'auto',
    });
  }

  if (message?.fileTxt) {
    content.push({
      type: 'input_file',
      filename: 'attached.txt',
      file_data: String(message.fileTxt),
    });
  }

  if (content.length === 0) {
    content.push({
      type: 'input_text',
      text: '（空メッセージ）',
    });
  }

  return { role, content };
}

function extractOutputText(response) {
  if (typeof response.output_text === 'string' && response.output_text.trim()) {
    return response.output_text;
  }

  const chunks = [];
  for (const item of response.output || []) {
    if (item.type !== 'message' || !Array.isArray(item.content)) continue;
    for (const part of item.content) {
      if (part.type === 'output_text' && typeof part.text === 'string') {
        chunks.push(part.text);
      }
      if (part.type === 'refusal' && typeof part.refusal === 'string') {
        chunks.push(part.refusal);
      }
    }
  }

  return chunks.join('\n').trim();
}

app.post('/api/chat', async (req, res) => {
  try {
    if (!process.env.OPENAI_API_KEY) {
      return res.status(500).json({ error: 'OPENAI_API_KEY が未設定です。' });
    }

    const {
      sys = '',
      msgs = [],
      maxTokens = 1024,
      msgLimit = 40,
      model = 'gpt-5.1',
      thinking = false,
    } = req.body || {};

    const input = Array.isArray(msgs)
      ? msgs.slice(-clamp(msgLimit, 1, 100, 40)).map(convertMessage)
      : [];

    let instructions = String(sys || '');
    if (thinking) {
      instructions += '\n【長考モード】少し丁寧に考えてから、自然な一通として返答する。生の思考過程は見せない。';
    }

    const response = await client.responses.create({
      model: normalizeModel(model),
      instructions,
      input,
      max_output_tokens: clamp(maxTokens, 64, 12000, 1024),
      store: false,
    });

    const text = extractOutputText(response);
    return res.json({
      t: text || '……うまく言葉が出なかった。もう一度送ってみて。',
      tk: null,
      response_id: response.id,
    });
  } catch (error) {
    const status = error?.status || error?.response?.status || 500;
    const message = error?.message || 'Unknown error';
    console.error('API error:', status, message);
    return res.status(status).json({ error: message });
  }
});

app.listen(port, () => {
  console.log(`YUKI UNIVERSE OpenAI版: http://localhost:${port}`);
});

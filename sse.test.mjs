async function* sseEvents(res) {
  const reader = res.body.pipeThrough(new TextDecoderStream()).getReader();
  let buf = '';
  for (;;) {
    const { value, done } = await reader.read();
    if (done) return;
    buf += value;
    let i;
    while ((i = buf.indexOf('\n\n')) !== -1) {
      const raw = buf.slice(0, i);
      buf = buf.slice(i + 2);
      let event = 'message', data = '';
      for (const line of raw.split('\n')) {
        if (line.startsWith('event:')) event = line.slice(6).trim();
        else if (line.startsWith('data:')) data += line.slice(5).trim();
      }
      yield { event, data: JSON.parse(data) };
    }
  }
}
// network chunks split events in awkward places, including mid-JSON
const chunks = ['event: token\ndata: {"t":"Hel', 'lo"}\n\nevent: tok', 'en\ndata: ' + JSON.stringify({ t: ' wo\nrld' }) + '\n', '\nevent: done\ndata: {"stop":"end_turn"}\n\n'];
const body = new ReadableStream({ start(c) { chunks.forEach((s) => c.enqueue(new TextEncoder().encode(s))); c.close(); } });
const out = [];
for await (const e of sseEvents(new Response(body))) out.push(e);
console.assert(out.length === 3 && out[0].data.t === 'Hello' && out[1].data.t === ' wo\nrld' && out[2].event === 'done', JSON.stringify(out));
console.log('ok', JSON.stringify(out));

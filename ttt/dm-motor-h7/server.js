const http = require('http');
const fs = require('fs');
const path = require('path');

const PORT = 8080;
const ROOT_DIR = __dirname;

const MIME_TYPES = {
    '.html': 'text/html; charset=utf-8',
    '.css': 'text/css; charset=utf-8',
    '.js': 'application/javascript; charset=utf-8',
    '.mjs': 'application/javascript; charset=utf-8',
    '.json': 'application/json; charset=utf-8',
    '.stl': 'model/stl',
    '.STL': 'model/stl',
    '.obj': 'model/obj',
    '.urdf': 'application/xml; charset=utf-8',
    '.xml': 'application/xml; charset=utf-8',
    '.png': 'image/png',
    '.jpg': 'image/jpeg',
    '.jpeg': 'image/jpeg',
    '.ico': 'image/x-icon',
    '.svg': 'image/svg+xml'
};

const server = http.createServer((req, res) => {
    // CORS headers
    res.setHeader('Access-Control-Allow-Origin', '*');
    res.setHeader('Access-Control-Allow-Methods', 'GET, HEAD, OPTIONS');
    res.setHeader('Access-Control-Allow-Headers', '*');

    if (req.method === 'OPTIONS') {
        res.writeHead(204);
        res.end();
        return;
    }

    if (req.method !== 'GET' && req.method !== 'HEAD') {
        res.writeHead(405, { 'Content-Type': 'text/plain' });
        res.end('Method Not Allowed');
        return;
    }

    let reqUrl = decodeURI(req.url.split('?')[0]);
    if (reqUrl === '/' || reqUrl === '') {
        reqUrl = '/arm_control_panel.html';
    }

    // Security check to avoid directory traversal
    const safePath = path.normalize(path.join(ROOT_DIR, reqUrl));
    if (!safePath.startsWith(ROOT_DIR)) {
        res.writeHead(403, { 'Content-Type': 'text/plain' });
        res.end('Forbidden');
        return;
    }

    fs.stat(safePath, (err, stats) => {
        if (err || !stats.isFile()) {
            res.writeHead(404, { 'Content-Type': 'text/plain' });
            res.end('404 Not Found: ' + reqUrl);
            return;
        }

        const ext = path.extname(safePath).toLowerCase();
        const contentType = MIME_TYPES[ext] || MIME_TYPES[path.extname(safePath)] || 'application/octet-stream';

        res.setHeader('Content-Type', contentType);
        res.setHeader('Content-Length', stats.size);
        
        if (ext === '.html') {
            res.setHeader('Cache-Control', 'no-cache, no-store, must-revalidate');
            res.setHeader('Pragma', 'no-cache');
            res.setHeader('Expires', '0');
        } else {
            res.setHeader('Cache-Control', 'public, max-age=3600');
        }
        res.setHeader('Last-Modified', stats.mtime.toUTCString());

        if (req.method === 'HEAD') {
            res.writeHead(200);
            res.end();
            return;
        }

        res.writeHead(200);
        const stream = fs.createReadStream(safePath);
        stream.pipe(res);
        stream.on('error', () => {
            if (!res.headersSent) res.writeHead(500);
            res.end();
        });
    });
});

server.on('error', (err) => {
    if (err.code === 'EADDRINUSE') {
        console.log(`==========================================================`);
        console.log(`[OK] Port ${PORT} is already running. Browser opened to: http://localhost:${PORT}/`);
        console.log(`==========================================================`);
        process.exit(0);
    } else {
        console.error('[ERROR] Server failed:', err.message);
        process.exit(1);
    }
});

server.listen(PORT, '0.0.0.0', () => {
    console.log(`==========================================================`);
    console.log(`[OK] 7-DOF Robotic Arm Server running at: http://localhost:${PORT}/`);
    console.log(`==========================================================`);
});

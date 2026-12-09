// Generated artifacts use the restricted, indexed triangle format checked by Flask.
class GeneratedOBJLoader {
    static matches(path) {
        return /^\/models\/job-[a-f0-9]{32}\.obj$/.test(path.split('?')[0]);
    }

    async load(url, onLoad, onProgress, onError, signal) {
        try {
            const response = await fetch(url, { signal });
            if (!response.ok || !response.body) throw new Error('Could not read the generated OBJ');
            onLoad(await this.parse(response.body, Number(response.headers.get('Content-Length')), onProgress));
        } catch (error) {
            onError(error);
        }
    }

    async parse(body, total, onProgress) {
        const maxBytes = 64 * 1024 * 1024;
        const maxRecord = 1024;
        if (total > maxBytes) throw new Error('Generated OBJ exceeds 64 MiB');

        const positions = new OBJBuffer(Float32Array);
        const colors = new OBJBuffer(Float32Array);
        const indices = new OBJBuffer(Uint32Array);
        let colored = false;
        const record = line => {
            if (line.length > maxRecord) throw new Error('Invalid OBJ record length');
            line = line.trim();
            if (!line || line.startsWith('#')) return;
            const [type, ...fields] = line.split(/\s+/);
            if (type === 'v' && (fields.length === 3 || fields.length === 6)) {
                const [x, y, z, r = 1, g = 1, b = 1] = fields.map(Number);
                positions.add(x, y, z);
                if (!colored && fields.length === 6) {
                    while (colors.length < positions.length - 3) colors.add(1, 1, 1);
                    colored = true;
                }
                if (colored) colors.add(r, g, b);
            } else if (type === 'f' && fields.length === 3) {
                indices.add(Number(fields[0]) - 1, Number(fields[1]) - 1, Number(fields[2]) - 1);
            } else {
                throw new Error('Invalid generated OBJ record');
            }
        };

        const reader = body.getReader();
        const decoder = new TextDecoder('utf-8', { fatal: true });
        let loaded = 0;
        let pending = '';
        try {
            while (true) {
                const { done, value } = await reader.read();
                if (done) break;
                loaded += value.byteLength;
                if (loaded > maxBytes) throw new Error('Generated OBJ exceeds 64 MiB');
                const chunk = pending + decoder.decode(value, { stream: true });
                let offset = 0;
                for (let end; (end = chunk.indexOf('\n', offset)) !== -1; offset = end + 1) {
                    record(chunk.slice(offset, end));
                }
                pending = chunk.slice(offset);
                if (pending.length > maxRecord) throw new Error('Invalid OBJ record length');
                onProgress?.({ loaded, total });
            }
            record(pending + decoder.decode());
        } catch (error) {
            await reader.cancel().catch(() => {});
            throw error;
        } finally {
            reader.releaseLock();
        }

        if (!positions.length || !indices.length) throw new Error('Generated OBJ has no triangles');
        const geometry = new THREE.BufferGeometry();
        geometry.setAttribute('position', new THREE.BufferAttribute(positions.finish(), 3));
        if (colored) geometry.setAttribute('color', new THREE.BufferAttribute(colors.finish(), 3));
        geometry.setIndex(new THREE.BufferAttribute(indices.finish(), 1));
        // Keep the shared buffers and bound only vertices drawn by faces.
        const bounds = new THREE.Box3();
        const vertex = new THREE.Vector3();
        for (const index of geometry.index.array) {
            bounds.expandByPoint(vertex.fromBufferAttribute(geometry.attributes.position, index));
        }
        geometry.boundingBox = bounds;
        geometry.boundingSphere = bounds.getBoundingSphere(new THREE.Sphere());
        // The original non-indexed loader uses per-face normals.
        const material = new THREE.MeshPhongMaterial({
            color: colored ? 0xffffff : 0xaaaaaa,
            vertexColors: colored, flatShading: true, specular: 0x111111, shininess: 25,
        });
        const object = new THREE.Group();
        object.add(new THREE.Mesh(geometry, material));
        return object;
    }
}

class OBJBuffer {
    constructor(ArrayType) {
        this.ArrayType = ArrayType;
        this.chunks = [];
        this.length = 0;
        this.chunkSize = 3 * 16384;
    }

    add(a, b, c) {
        const offset = this.length % this.chunkSize;
        if (!offset) this.chunks.push(new this.ArrayType(this.chunkSize));
        const chunk = this.chunks[this.chunks.length - 1];
        chunk[offset] = a;
        chunk[offset + 1] = b;
        chunk[offset + 2] = c;
        this.length += 3;
    }

    finish() {
        const result = new this.ArrayType(this.length);
        for (let index = 0; index < this.chunks.length; index++) {
            const offset = index * this.chunkSize;
            result.set(this.chunks[index].subarray(0, this.length - offset), offset);
            this.chunks[index] = null;
        }
        return result;
    }
}

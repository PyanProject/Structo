function fitModel(camera, controls, model) {
    if (!model) return;
    const box = new THREE.Box3().setFromObject(model);
    if (box.isEmpty()) return;
    const sphere = box.getBoundingSphere(new THREE.Sphere());
    const vertical = THREE.MathUtils.degToRad(camera.fov / 2);
    const horizontal = Math.atan(Math.tan(vertical) * camera.aspect);
    const distance = Math.max(sphere.radius, 0.001) * 1.15 / Math.sin(Math.min(vertical, horizontal));

    const damping = controls.enableDamping;
    controls.enableDamping = false;
    controls.reset();
    camera.position.copy(sphere.center).add(new THREE.Vector3(0, 0, distance));
    camera.near = Math.max(distance / 1000, 0.000001);
    camera.far = Math.max(distance * 100, 1000);
    camera.updateProjectionMatrix();
    controls.target.copy(sphere.center);
    controls.update();
    controls.saveState();
    controls.enableDamping = damping;
}

function disposeModel(model) {
    model?.traverse(child => {
        child.geometry?.dispose();
        const materials = Array.isArray(child.material) ? child.material : [child.material];
        materials.forEach(material => material?.dispose());
    });
}

function createModelViewer(container) {
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x252525);
    const camera = new THREE.PerspectiveCamera(60, 1, 0.1, 1000);
    camera.position.z = 5;
    const renderer = new THREE.WebGLRenderer({ antialias: true });
    container.appendChild(renderer.domElement);
    const controls = new THREE.OrbitControls(camera, renderer.domElement);
    scene.add(new THREE.AmbientLight(0xffffff, 0.65));
    const light = new THREE.DirectionalLight(0xffffff, 0.8);
    light.position.set(1, 1, 1);
    scene.add(light);
    let model;

    const resize = () => {
        const width = Math.max(container.clientWidth, 1);
        const height = Math.max(container.clientHeight, 1);
        renderer.setSize(width, height);
        camera.aspect = width / height;
        camera.updateProjectionMatrix();
        fitModel(camera, controls, model);
    };
    const observer = new ResizeObserver(resize);
    observer.observe(container);
    resize();
    renderer.setAnimationLoop(() => renderer.render(scene, camera));
    return {
        renderer,
        show(object) {
            if (model) scene.remove(model);
            disposeModel(model);
            model = object;
            scene.add(model);
            fitModel(camera, controls, model);
        },
        reset() { fitModel(camera, controls, model); },
        dispose() {
            observer.disconnect();
            controls.dispose();
            disposeModel(model);
            renderer.setAnimationLoop(null);
            renderer.dispose();
            renderer.forceContextLoss();
            renderer.domElement.remove();
        },
    };
}

async function fetchModelObject(url, signal) {
    const response = await fetch(url, { signal });
    if (response.status === 404) return null;
    if (!response.ok || !response.body) throw new Error('Model unavailable');
    if (GeneratedOBJLoader.matches(url)) {
        return new GeneratedOBJLoader().parse(response.body, Number(response.headers.get('Content-Length')));
    }
    const object = new THREE.OBJLoader().parse(await response.text());
    let validPositions = true;
    object.traverse(child => {
        const positions = child.geometry?.getAttribute('position');
        if (positions && validPositions) validPositions = positions.array.every(Number.isFinite);
    });
    // Three.js can omit NaN coordinates when it computes the bounding box.
    const bounds = new THREE.Box3().setFromObject(object);
    if (!validPositions || bounds.isEmpty() || ![...bounds.min.toArray(), ...bounds.max.toArray()].every(Number.isFinite)) {
        disposeModel(object);
        throw new Error('Invalid OBJ bounds');
    }
    return object;
}

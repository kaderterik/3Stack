/* Offline B / E0 avatar audit. Pass the local fixture and Playwright locations. */
const fs = require('node:fs')
const path = require('node:path')
const assert = require('node:assert/strict')
const [folder, base, playwright, photoFolder, ...selection] = process.argv.slice(2)
const { chromium } = require(playwright)
const read = (file) => JSON.parse(fs.readFileSync(file))
const views = ['front', 'rightOblique', 'leftOblique']

async function render(page, models, realPhotos) {
  return page.evaluate(async ({ models, realPhotos }) => {
    const T = await import('/node_modules/.vite/deps/three.js')
    const { makeFlameGeometry } = await import('/src/services/flameGeometry.ts')
    const { bakeFlameTexture } = await import('/src/services/flameTexture.ts')
    const { requiredViews, requireFacePhoto } = await import('/src/services/facePhoto.ts')
    const { serializeModel } = await import('/src/utils/glbExporter.ts')
    const { GLTFLoader } = await import('/node_modules/three/examples/jsm/loaders/GLTFLoader.js')
    const { relativeNoseConfig } = await import('/src/utils/relativeNoseConfig.ts')
    const { createRelativeNoseAdapter } = await import('/src/adapters/relativeNoseAdapter.ts')
    const output = {}
    const checks = {}
    const names = ['B', 'E0']
    const signal = new AbortController().signal
    const photos = realPhotos ? [] : null
    if (photos) {
      for (const [i, encoded] of realPhotos.entries()) {
        const bytes = Uint8Array.from(atob(encoded), (value) => value.charCodeAt(0))
        photos.push(await requireFacePhoto(new File([bytes], 'source.jpeg', { type: 'image/jpeg' }), requiredViews[i], signal))
      }
    }

    const light = new T.Scene()
    light.add(new T.HemisphereLight('#e3edff', '#66534d', 1.32))
    const key = new T.DirectionalLight('#ffede3', 2.05)
    key.position.set(-.35, .5, .5)
    const fill = new T.DirectionalLight('#e3e9ff', .52)
    fill.position.set(.3, .1, -.4)
    light.add(key, fill)
    light.background = new T.Color('#192131')
    const renderer = new T.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true })
    renderer.setSize(448, 496)
    const source = models.B.positions
    const box = new T.Box3().setFromPoints(source.map((p) => new T.Vector3(...p)))
    const center = box.getCenter(new T.Vector3())
    const height = box.max.y - box.min.y
    const vertexAt = (id) => new T.Vector3(...models.B.landmarks[models.B.sourceIndices.indexOf(id)])
    const nose = vertexAt(4).lerp(vertexAt(168), .32)
    const azimuths = [0, 45, -45]
    const viewNames = ['front', 'right', 'left']

    function syntheticMap() {
      const canvas = document.createElement('canvas')
      canvas.width = canvas.height = 256
      const context = canvas.getContext('2d')
      const pixels = context.createImageData(256, 256)
      for (let y = 0; y < 256; y++) for (let x = 0; x < 256; x++) {
        const pigment = 5 * Math.sin(x / 17 + y / 10) + 4 * Math.cos(x / 7 - y / 11)
        pixels.data.set([174 + pigment, 133 + .78*pigment, 115 + .70*pigment, 255], (y*256+x)*4)
      }
      context.putImageData(pixels, 0, 0)
      const texture = new T.CanvasTexture(canvas)
      texture.colorSpace = T.SRGBColorSpace
      return texture
    }

    function capture(name, detail, degrees) {
      const centerPoint = detail ? nose : center
      const h = detail ? .049 : height*.60
      const w = h * 448/496
      const camera = new T.OrthographicCamera(-w,w,h,-h,.005,2)
      const angle = degrees*Math.PI/180
      camera.position.copy(centerPoint).add(new T.Vector3(-Math.sin(angle)*.52,0,Math.cos(angle)*.52))
      camera.lookAt(centerPoint)
      renderer.render(light, camera)
      output[name] = renderer.domElement.toDataURL('image/jpeg', .92)
    }

    const clay = new T.MeshStandardMaterial({ color: '#b7bdc9', roughness: .85 })
    let syntheticUV
    let signature
    for (const name of names) {
      const fit = models[name]
      const { geometry, mouthRange } = makeFlameGeometry(new Float32Array(fit.positions.flat()), new Uint32Array(fit.triangles))
      if (!photos && !syntheticUV) {
        const positions = geometry.getAttribute('position')
        const uv = []
        for (let i = 0; i < positions.count; i++) {
          uv.push(.5 + Math.atan2(positions.getX(i), positions.getZ(i)) / (2*Math.PI),
                  (positions.getY(i)-box.min.y)/height)
        }
        syntheticUV = new T.Float32BufferAttribute(uv, 2)
      }
      const display = photos
        ? await bakeFlameTexture(geometry, mouthRange, fit, photos, signal)
        : { geometry, texture: syntheticMap(), textureCoverage: null }
      if (!photos) display.geometry.setAttribute('uv', syntheticUV)
      else geometry.dispose()
      const skin = new T.MeshStandardMaterial({ map: display.texture, roughness: .80 })
      const mesh = new T.Mesh(display.geometry, skin)
      mesh.name = 'Head'
      const glbScene = new T.Scene()
      glbScene.add(mesh)
      const blob = await serializeModel(glbScene)
      const gltf = await new GLTFLoader().parseAsync(await blob.arrayBuffer(), '')
      const head = gltf.scene.getObjectByName('Head')
      if (!head?.geometry.getAttribute('uv') || !head.material.map) throw new Error('GLB round-trip lost its texture')
      const newUv = head.geometry.getAttribute('uv').array
      const newIndices = head.geometry.index?.array ?? []
      if (signature && ([...newUv].some((v, i) => v !== signature.uv[i]) || newUv.length !== signature.uv.length
        || [...newIndices].some((v, i) => v !== signature.indices[i]) || newIndices.length !== signature.indices.length)) {
        throw new Error('Comparison changed UV coordinates or indices')
      }
      signature = { uv: newUv.slice(), indices: Array.from(newIndices) }

      let sliderProbe = null
      if (photos) {
        const config = relativeNoseConfig(fit.landmarks, fit.sourceIndices)
        const adapter = createRelativeNoseAdapter(gltf.scene, config.method.landmarks)
        if (!adapter || adapter.supported.length !== 6) throw new Error('Missing relative nose controls')
        const before = adapter.geometry.getAttribute('position').array.slice()
        const neutral = Object.fromEntries(adapter.supported.map((name) => [name, 0]))
        const controls = {}
        for (const control of adapter.supported) {
          adapter.apply({ ...neutral, [control]: .5 })
          const changed = adapter.geometry.getAttribute('position').array.some((v, i) => v !== before[i])
          adapter.apply(neutral)
          const reset = adapter.geometry.getAttribute('position').array.every((v, i) => v === before[i])
          if (!changed || !reset) throw new Error('Control did not move or reset geometry: ' + control)
          controls[control] = { changed, reset }
        }
        adapter.geometry.dispose()
        sliderProbe = controls
      }
      light.add(gltf.scene)
      const material = head.material
      for (const mode of ['texture', 'grey']) {
        head.material = mode === 'texture' ? material : clay
        for (const [i, angle] of azimuths.entries()) {
          capture(name + '-' + mode + '-' + viewNames[i], false, angle)
          capture(name + '-' + mode + '-nose-' + viewNames[i], true, angle)
        }
      }
      light.remove(gltf.scene)
      checks[name] = { glbBytes: blob.size, uvCount: newUv.length / 2, texture: photos ? 'production-bake' : 'shared-procedural',
        coverage: display.textureCoverage, sliderProbe }
      material.map.dispose()
      material.dispose()
      head.geometry.dispose()
      skin.dispose()
      display.texture.dispose()
      display.geometry.dispose()
    }
    clay.dispose()
    renderer.dispose()
    renderer.forceContextLoss()
    return { output, checks }
  }, { models, realPhotos })
}

async function main() {
  const browser = await chromium.launch({ args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader'] })
  try {
    const cases = fs.readdirSync(folder).filter((name) => (!selection.length || selection.includes(name))
      && fs.existsSync(path.join(folder,name,'E0.json')))
    assert.ok(cases.length)
    for (const name of cases) {
      const local = path.join(folder, name)
      const context = await browser.newContext({ serviceWorkers: 'block' })
      try {
        await context.route('**/*', (route) => route.request().url().startsWith(base + '/') ? route.continue() : route.abort())
        const page = await context.newPage()
        await page.goto(base, { waitUntil: 'domcontentloaded' })
        const models = { B: read(path.join(local, 'B.json')), E0: read(path.join(local, 'E0.json')) }
        const realPhotos = name.startsWith('real-') ? views.map((view) => fs.readFileSync(
          path.join(photoFolder, name.replace('real-', 'set-'), view+'-original.jpeg')).toString('base64')) : null
        const { output, checks } = await render(page, models, realPhotos)
        for (const [stem, data] of Object.entries(output)) {
          fs.writeFileSync(path.join(local, 'avatar-'+stem+'.jpg'), Buffer.from(data.split(',')[1], 'base64'))
        }
        fs.writeFileSync(path.join(local,'avatar-checks.json'), JSON.stringify(checks,null,2))
        console.log('Rendered', name)
      } finally {
        await context.close()
      }
    }
  } finally {
    await browser.close()
  }
}
main().catch((error) => { console.error(error); process.exitCode = 1 })

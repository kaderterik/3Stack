/* Real-photo comparisons through each triplet's fixed perspective. Network traffic stays on localhost. */
const fs = require('node:fs')
const path = require('node:path')
const [cases, photosRoot, origin, playwright] = process.argv.slice(2)
const { chromium } = require(playwright)
const names = ['front', 'rightOblique', 'leftOblique']

async function render(page, input) {
  return page.evaluate(async ({ record, files }) => {
    const T = await import('/node_modules/.vite/deps/three.js')
    const { requireFacePhoto, requiredViews } = await import('/src/services/facePhoto.ts')
    const { bakeFlameTexture } = await import('/src/services/flameTexture.ts')
    const { makeFlameGeometry } = await import('/src/services/flameGeometry.ts')
    const { relativeNoseConfig } = await import('/src/utils/relativeNoseConfig.ts')
    const { createRelativeNoseAdapter } = await import('/src/adapters/relativeNoseAdapter.ts')
    const { serializeModel } = await import('/src/utils/glbExporter.ts')
    const { GLTFLoader } = await import('/node_modules/three/examples/jsm/loaders/GLTFLoader.js')

    const signal = new AbortController().signal
    const output = {}, tests = {}
    const photos = []
    for (const [i, data] of files.entries()) {
      const bytes = Uint8Array.from(atob(data), (char) => char.charCodeAt(0))
      const photo = await requireFacePhoto(new File([bytes], 'source.jpeg', { type: 'image/jpeg' }),
                                           requiredViews[i], signal)
      photos.push(photo)
    }
    const scene = new T.Scene()
    scene.background = new T.Color('#192131')
    scene.add(new T.HemisphereLight('#e3edff', '#66534d', 1.25))
    const lamp = new T.DirectionalLight('#ffede3', 1.6)
    lamp.position.set(-.5, 1, 1)
    scene.add(lamp)
    const renderer = new T.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true })
    const grey = new T.MeshStandardMaterial({ color: '#b7bdc9', roughness: .80 })

    function capture(source, view, key) {
      const [width, height] = record.sizes[view]
      const crop = document.createElement('canvas')
      const n = record.models.B.sourceIndices.indexOf(4)
      const [x, y] = record.models.B.anchorUV[view][n]
      const side = Math.round(Math.min(width,height)*.25)
      const left = Math.round(x*width-side/2)
      const top = Math.round(y*height-side*.64)
      const scale = Math.min(1, 760/height)
      const frame = document.createElement('canvas')
      frame.width = Math.round(width*scale)
      frame.height = Math.round(height*scale)
      frame.getContext('2d').drawImage(source,0,0,frame.width,frame.height)
      output[key+'-frame'] = frame.toDataURL('image/jpeg',.93)
      crop.width = crop.height = 318
      crop.getContext('2d').drawImage(source,left*source.width/width,top*source.height/height,
                                      side*source.width/width,side*source.height/height,0,0,318,318)
      output[key+'-nose'] = crop.toDataURL('image/jpeg',.93)
    }

    function pose(production, native, shape, points, basis) {
      const local = native.clone()
      const position = local.getAttribute('position')
      const matrix = new T.Matrix3().set(...basis[0],...basis[1],...basis[2]).transpose()
      const pivot = new T.Vector3()
      for (let i=0; i<points.length; i++) {
        const estimate = new T.Vector3(...shape[i]).applyMatrix3(matrix)
        const sample = points[i]
        pivot.add(new T.Vector3(sample[0],sample[1],-sample[2]).sub(estimate))
      }
      pivot.divideScalar(points.length)
      for (let i=0; i<position.count; i++) {
        if (i<points.length) {
          const [x,y,z] = points[i]
          position.setXYZ(i,x,y,-z)
        } else {
          const approx = new T.Vector3().fromBufferAttribute(position,i).applyMatrix3(matrix).add(pivot)
          position.setXYZ(i,...approx.toArray())
        }
      }
      position.needsUpdate = true
      local.computeVertexNormals()
      const flat = local.toNonIndexed()
      flat.setAttribute('uv',production.getAttribute('uv'))
      local.dispose()
      return flat
    }

    let referenceUV
    for (let view=0; view<photos.length; view++) capture(photos[view].canvas,view,'source-'+view)
    for (const method of ['B','E0','ANR']) {
      const fit = record.models[method]
      const { geometry, mouthRange } = makeFlameGeometry(new Float32Array(fit.positions.flat()),new Uint32Array(fit.triangles))
      const display = await bakeFlameTexture(geometry,mouthRange,fit,photos,signal)
      const mat = new T.MeshStandardMaterial({ map: display.texture, roughness: .80 })
      const canonical = new T.Mesh(display.geometry, mat)
      canonical.name = 'Head'
      const exportScene = new T.Scene()
      exportScene.add(canonical)
      const glb = await serializeModel(exportScene)
      const reopened = await new GLTFLoader().parseAsync(await glb.arrayBuffer(),'')
      const head = reopened.scene.getObjectByName('Head')
      const uv = head.geometry.getAttribute('uv').array
      if (referenceUV && (uv.length !== referenceUV.length || uv.some((value, i) => value !== referenceUV[i]))) {
        throw new Error('UV changed after export')
      }
      referenceUV = uv.slice()
      const config = relativeNoseConfig(fit.landmarks,fit.sourceIndices)
      const sliders = createRelativeNoseAdapter(reopened.scene,config?.method.landmarks)
      if (!sliders || sliders.supported.length !== 6) throw new Error('Missing nose controls')
      const originals = sliders.geometry.getAttribute('position').array.slice()
      const zeros = Object.fromEntries(sliders.supported.map((key) => [key,0]))
      for (const control of sliders.supported) {
        sliders.apply({...zeros,[control]:.5})
        if (sliders.geometry.getAttribute('position').array.every((v,i) => v===originals[i])) {
          throw new Error(control+' did not deform geometry')
        }
        sliders.apply(zeros)
        if (!sliders.geometry.getAttribute('position').array.every((v,i) => v===originals[i])) {
          throw new Error(control+' did not reset geometry')
        }
      }
      tests[method] = { glbBytes:glb.size, uvCount:uv.length/2, controls:sliders.supported,
                        textureCoverage:display.textureCoverage }
      sliders.geometry.dispose()
      head.material.map.dispose()
      head.material.dispose()
      head.geometry.dispose()

      for (let view=0; view<3; view++) {
        const [w,h] = record.sizes[view]
        const focal = record.focal[view]
        const camera = new T.PerspectiveCamera(2*Math.atan(h/(2*focal*w))*180/Math.PI,w/h,.01,4.)
        const data = pose(display.geometry,geometry,fit.positions,record.cameras[method][view],record.rotations[view])
        const mesh = new T.Mesh(data, mat)
        scene.add(mesh)
        const factor=Math.min(1,760/h)
        renderer.setSize(Math.round(w*factor),Math.round(h*factor))
        for (const [style,material] of [['texture',mat],['grey',grey]]) {
          mesh.material = material
          renderer.render(scene,camera)
          capture(renderer.domElement,view,method+'-'+style+'-'+view)
        }
        scene.remove(mesh)
        data.dispose()
      }
      mat.dispose()
      display.texture.dispose()
      display.geometry.dispose()
      geometry.dispose()
    }
    grey.dispose()
    renderer.dispose()
    renderer.forceContextLoss()
    return { output, tests }
  },input)
}

async function main() {
  const browser = await chromium.launch({args:['--use-angle=swiftshader','--enable-unsafe-swiftshader']})
  try {
    for (const index of [1,2]) {
      const root = path.join(cases,'real-'+index)
      const context = await browser.newContext({ serviceWorkers: 'block' })
      try {
        await context.route('**/*',(route) => route.request().url().startsWith(origin+'/') ? route.continue() : route.abort())
        const page = await context.newPage()
        await page.goto(origin,{waitUntil:'domcontentloaded'})
        const record = JSON.parse(fs.readFileSync(path.join(root,'posed.json')))
        const files = names.map((view) => fs.readFileSync(path.join(photosRoot,'set-'+index,view+'-original.jpeg')).toString('base64'))
        const { output, tests } = await render(page,{record,files})
        for (const [key,data] of Object.entries(output)) {
          fs.writeFileSync(path.join(root,key+'.jpg'),Buffer.from(data.split(',')[1],'base64'))
        }
        fs.writeFileSync(path.join(root,'render-checks.json'),JSON.stringify(tests,null,2))
        console.log('Rendered real-'+index)
      } finally {
        await context.close()
      }
    }
  } finally {
    await browser.close()
  }
}
main().catch((error) => { console.error(error); process.exitCode = 1 })

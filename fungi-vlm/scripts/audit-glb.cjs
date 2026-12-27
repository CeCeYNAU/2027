/* Optional full glTF 2.0 checks using the validator already present in the raw project. */
const fs = require('node:fs')
const path = require('node:path')
const crypto = require('node:crypto')
const root = path.resolve(process.argv[2] || '../数据集')
const out = path.resolve(process.argv[3] || './artifacts/audit')
const folder = process.argv[4] ? path.resolve(process.argv[4]) : path.join(root, 'raw', 'models3d')
const validator = require(require.resolve('gltf-validator', {paths: [path.join(root, 'scripts', 'tools'), __dirname]}))

async function main () {
  const entries = fs.readdirSync(folder, {withFileTypes: true})
    .filter(d => d.isDirectory() && /^\d+$/.test(d.name))
    .sort((a,b) => Number(a.name)-Number(b.name))
  fs.mkdirSync(out,{recursive:true})
  const results = []
  for (const item of entries) {
    const id = Number(item.name)
    try {
      const bytes = fs.readFileSync(path.join(folder,item.name,'model_decompressed.glb'))
      const report = await validator.validateBytes(new Uint8Array(bytes), {format: 'glb', maxIssues: 100, writeTimestamp: false})
      const data = JSON.parse(bytes.subarray(20,20+bytes.readUInt32LE(12)).toString('utf8'))
      const shapes = data.meshes.flatMap(m => m.primitives)
      const textured = data.images?.length > 0 && data.images.every(m => typeof m.bufferView === 'number') &&
        shapes.every(p => p.attributes.TEXCOORD_0 !== undefined &&
          data.materials[p.material]?.pbrMetallicRoughness?.baseColorTexture?.index !== undefined)
      results.push({id,bytes:bytes.length,sha256:crypto.createHash('sha256').update(bytes).digest('hex'),
        self_contained: data.buffers.every(v=>!v.uri) && !!textured,
        triangles: shapes.reduce((n,p)=>n+data.accessors[p.indices].count/3,0),
        vertices: shapes.reduce((n,p)=>n+data.accessors[p.attributes.POSITION].count,0),
        errors: report.issues.numErrors, warnings: report.issues.numWarnings, truncated:report.issues.truncated,
        messages: [...new Set(report.issues.messages.filter(m=>m.severity<2).map(m=>m.code))]})
    } catch (e) {
      results.push({id,errors:1,message:String(e)})
    }
    if(results.length % 100 === 0) console.log('Checked GLBs',results.length)
  }
  const stats={version:validator.version(),count:results.length,errors:results.filter(r=>r.errors).length,
    warnings:results.filter(r=>r.warnings).length, embedded:results.filter(r=>r.self_contained).length,
    unique:new Set(results.map(r=>r.sha256)).size, bytes:results.reduce((a,r)=>a+(r.bytes||0),0)}
  fs.writeFileSync(path.join(out,'glb_validation.json'),JSON.stringify({stats,results},null,2)+'\n')
  console.log(stats)
}
main().catch(e=>{console.error(e);process.exitCode=1})

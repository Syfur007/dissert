// Execute using functions.exec. Set all parameters from a verified job ledger.
// A generation is committed only after its local and Library copies match
// the SHA-256 computed remotely at a stopped training boundary.
// The caller must stop before the next chunk if this function throws.
async function commitBoundary({session,remotePath,job,epoch}) {
  if (!/^[a-z0-9-]+$/.test(session) || !/^[a-z0-9-]+$/.test(job) ||
      !Number.isSafeInteger(epoch) || epoch < 1 ||
      !/^\/content\/[a-zA-Z0-9_./-]+\/last\.pt$/.test(remotePath) ||
      remotePath.includes('..')) throw Error('invalid boundary');
  const name = `cue-${job}-epoch${epoch}.pt`;
  const local = `/workspace/${name}`;
  const root = '/tmp/cue-colab';
  const shell = `cd ${root} && source env2 && bin/colab`;
  const info = await boundaryCommand({cmd:`${shell} exec -s ${session} --timeout 60 <<'PY'
import hashlib,os
p='${remotePath}'
print(os.path.getsize(p),hashlib.file_digest(open(p,'rb'),'sha256').hexdigest())
PY`});
  const match = info.output.match(/(\d+) ([0-9a-f]{64})/);
  if(info.exit_code!==0 || !match) throw Error('remote hash unavailable');
  const size=Number(match[1]), hash=match[2];
  const pulled=await boundaryCommand({cmd:`${shell} download -s ${session} ${remotePath} ${local} && echo '${hash}  ${local}' | sha256sum -c`});
  if(pulled.exit_code!==0) throw Error('pull mismatch');
  const u=(await tools.mcp__codex_apps__library_prepare_uploads({uploads:[{file_name:name,workspace_path:local,file_size_bytes:size,purpose:'create_library_file'}]})).structuredContent.uploads[0];
  if(u.upload_url) {
    const headers=Object.entries(u.required_headers).map(([k,v])=>`-H '${k}: ${v}'`).join(' ');
    const sent=await boundaryCommand({cmd:`curl -fsS -T ${local} ${headers} '${u.upload_url}'`});
    if(sent.exit_code!==0) throw Error('upload failed');
  }
  const id=(await tools.mcp__codex_apps__library_finalize_uploads({uploads:[u]})).structuredContent.results[0].library_file_id;
  const transfer=(await tools.mcp__codex_apps__library_prepare_materialize({items:[{library_file_id:id}],destination:{directory:'/workspace/audit-readback'}})).structuredContent.transfers[0];
  const restored=`/workspace/audit-readback/${name}`;
  const check=await boundaryCommand({cmd:`${transfer.download_url?`curl -fsSL '${transfer.download_url}' -o ${restored} && `:''}cmp ${local} ${restored}`});
  if(check.exit_code!==0) throw Error('durable readback mismatch');
  return {job,epoch,remotePath,sha256:hash,bytes:size,library_id:id,readback_verified:true};
}

async function boundaryCommand(args) {
  let result = await tools.exec_command(args), output = result.output;
  while (result.session_id) {
    result = await tools.write_stdin({session_id:result.session_id,chars:"",yield_time_ms:30000});
    output += result.output;
  }
  return {...result,output};
}

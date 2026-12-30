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
  const shell = `cd ${root} && source env2 && timeout 150 bin/colab`;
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

// Recover only a validated receipt. Refuse to overwrite a different generation.
async function recoverBoundary({session,receipt:r}) {
  if(!r.readback_verified || !/^libfile_[0-9a-f]{32}$/.test(r.library_id) ||
      !/^[0-9a-f]{64}$/.test(r.sha256) || !/^[a-z0-9-]+$/.test(session) ||
      !/^[a-z0-9-]+$/.test(r.job) || !Number.isSafeInteger(r.epoch) || r.epoch<1 ||
      !/^\/content\/[a-zA-Z0-9_./-]+\/last\.pt$/.test(r.remotePath) ||
      r.remotePath.includes('..')) throw Error('invalid receipt');
  const name='cue-'+r.job+'-epoch'+r.epoch+'.pt';
  const dir='/workspace/audit-readback', local=dir+'/'+name;
  const tr=(await tools.mcp__codex_apps__library_prepare_materialize({items:[{library_file_id:r.library_id}],destination:{directory:dir}})).structuredContent.transfers[0];
  const cmd=(tr.download_url?"curl -fsSL '"+tr.download_url+"' -o "+local+" && ":"")+"echo '"+r.sha256+"  "+local+"' | sha256sum -c";
  if((await boundaryCommand({cmd})).exit_code!==0)throw Error('private readback failed');
  const shell='cd /tmp/cue-colab && source env2 && timeout 150 bin/colab';
  const temp='/content/'+r.sha256+'.part';
  const sent=await boundaryCommand({cmd:shell+' upload -s '+session+' '+local+' '+temp});
  if(sent.exit_code!==0)throw Error('restore transfer failed');
  const check=await boundaryCommand({cmd:`${shell} exec -s ${session} --timeout 90 <<'PY'
import hashlib,pathlib,torch
def digest(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
temp=pathlib.Path('${temp}')
dst=pathlib.Path('${r.remotePath}')
assert digest(temp)=='${r.sha256}'
d=torch.load(temp,map_location='cpu',weights_only=True)
assert d['history'][-1]['epoch']==${r.epoch}
assert not dst.exists() or digest(dst)==digest(temp)
dst.parent.mkdir(parents=True,exist_ok=True)
temp.replace(dst)
print('RESTORED',digest(dst),d['key'])
PY`});
  if(check.exit_code!==0 || !check.output.includes('RESTORED '+r.sha256))throw Error('cold restore unconfirmed');
  return check.output.trim();
}

import json, subprocess, re, hashlib
from pathlib import Path
from PIL import Image
root=Path('.')
files=subprocess.check_output(['git','ls-files','--cached','--others','--exclude-standard'],text=True).splitlines()
patterns={
 'private_key':r'-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----',
 'github_token':r'\b(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{40,})',
 'aws_access_key':r'\b(?:AKIA|ASIA)[A-Z0-9]{16}\b',
 'credential_url':r'(?i)\b(?:postgres(?:ql)?|mysql|mongodb(?:\+srv)?|https?)://[^\s/:]+:[^\s/@]+@',
 'assigned_secret':r'''(?im)\b(?:api[_-]?key|secret[_-]?key|access[_-]?token|password)\s*[:=]\s*["'][^"'\r\n]{12,}["']''',
 'email':r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b',
 'absolute_user_path':r'(?i)(?:C:[/\\]Users[/\\][^/\\\s]+|/home/[^/\s]+)',
}
findings=[];metadata=[]
for f in sorted(set(files)):
 p=root/f
 if not p.is_file() or f == 'docs/publication-scan.json': continue
 if p.suffix.lower() in ('.png','.jpg','.jpeg'):
  with Image.open(p) as im:
   metadata.append({'path':f,'exif_fields':len(im.getexif()),'metadata_keys':sorted(im.info)})
 try: s=p.read_text(encoding='utf-8-sig')
 except (UnicodeError,OSError): continue
 for kind,pattern in patterns.items():
  for m in re.finditer(pattern,s):
   # Record positions and kinds only; never copy possible secrets into reports.
   findings.append({'path':f,'line':s.count('\n',0,m.start())+1,'kind':kind})
sample_metadata=[m for m in metadata if m['path'].startswith('holdout_test_set/')]
report={'files_scanned':len(set(files)),
 'credential_findings':[x for x in findings if x['kind'] not in ('email','absolute_user_path')],
 'personal_info_candidates':[x for x in findings if x['kind'] in ('email','absolute_user_path')],
 'sample_image_metadata':{'images_inspected':len(sample_metadata), 'images_with_exif':sum(m['exif_fields'] > 0 for m in sample_metadata), 'metadata_keys':sorted({k for m in sample_metadata for k in m['metadata_keys']})},
 'screenshot_metadata':[m for m in metadata if m['path'].startswith('docs/screenshots/')],
 'scope':'Current tracked and proposed text files, plus image metadata. Binary model weights and original Git history are not a comprehensive secret-scan target. Source specimen identifiers intentionally remain in inherited sample filenames and the public index.'}
Path('docs/publication-scan.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))

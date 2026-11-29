#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Writes gfx/cap/cap_procs.inc: the signature of every NVN1 and NVN2 proc the runtimes know, for the capture's
recorder (what to read from the registers and from guest memory at each call) and its replay (what to translate).

Sources, in order of precedence for a proc's prototype:
  1. nvn.h of the runtimes (h1k421, MIT; dkb-ps5/runtime/nvn.h): the PFNNVN*PROC typedefs, and the struct sizes,
     measured by compiling a program against it with the host's C compiler.
  2. gfx/tools/cap_sigs.txt: hand-written prototypes and overrides (array sizes, owned memory, classes, flags).
  3. Recompia's NVN2 table (runtime/src/gfx/nvn/nvn2_procs.tsv, GPL-3.0; read from Pokopia's SDK: argument classes
     p/i/l/f/d per register, checked in assembly or Hex-Rays' reading), for procs nvn.h lacks. Rows it marks
     unreliable, no-op stubs and struct-by-value ones are left out.
  4. Prototype comments in the runtimes' implementations ("// void nvnX(T a, ...)", with {A,B} and [X] expanded).
  5. The implementations' use of the argument registers (arg_x/arg_p/arg_s, Grapnel's U64/P/PN/F): a proc whose body
     passes the context on to a helper cannot be read that way and stays raw.
  6. Nothing: a proc only named in a list is recorded raw (x0-x7, v0-v7) and flagged.
Names: the union of dkb-ps5 nvn_procs.inc and nvn_procs_nvn2.inc, Orbitals nvn_procs.inc and nvn2_procs.inc, Grapnel's
impls[] (host/nvn_native.c) and nxnative's dm/gfx/nvn/names.txt. Only names and signatures are read: no game data.

  python3 gfx/tools/gen_cap_procs.py [--nx /Volumes/Working/Git/nx] [--check]

--check regenerates in memory and exits 1 when the committed table differs.
"""
import argparse
import itertools
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
OUT = ROOT / 'gfx' / 'cap' / 'cap_procs.inc'
SIGS = ROOT / 'gfx' / 'tools' / 'cap_sigs.txt'

KINDS = {'val': 'CG_CAP_A_VAL', 'bool': 'CG_CAP_A_BOOL', 'f32': 'CG_CAP_A_F32', 'f64': 'CG_CAP_A_F64',
         'obj': 'CG_CAP_A_OBJ', 'objarr': 'CG_CAP_A_OBJARR', 'in': 'CG_CAP_A_IN', 'out': 'CG_CAP_A_OUT',
         'str': 'CG_CAP_A_STR', 'ptr': 'CG_CAP_A_PTR', 'gpuaddr': 'CG_CAP_A_GPUADDR', 'handle': 'CG_CAP_A_HANDLE',
         'callback': 'CG_CAP_A_CALLBACK', 'void': 'CG_CAP_A_VOID', 'defer': 'CG_CAP_A_DEFER'}
CLASSES = ['other', 'get', 'init', 'fini', 'defaults', 'cmd', 'queue', 'data', 'lookup', 'wait']
FLAGS = {'sync': 'CG_CAP_F_SYNC', 'present': 'CG_CAP_F_PRESENT', 'beginrec': 'CG_CAP_F_BEGINREC',
         'endrec': 'CG_CAP_F_ENDREC', 'acquire': 'CG_CAP_F_ACQUIRE', 'nosync': 'CG_CAP_F_NOSYNC'}
ELEMS = ['raw', 'bufrange', 'shaderdata', 'mapreq', 'hcmd', 'htex', 'himg', 'hstex', 'hssamp']
HANDLES = {'NVNcommandHandle': 'cmd', 'NVNtextureHandle': 'tex', 'NVNimageHandle': 'img',
           'NVNseparateTextureHandle': 'stex', 'NVNseparateSamplerHandle': 'ssamp'}
HANDLE_IDS = ['none', 'cmd', 'tex', 'img', 'stex', 'ssamp']
SCALARS = {'float', 'double', 'int', 'uint32_t', 'int32_t', 'uint64_t', 'int64_t', 'size_t', 'ptrdiff_t', 'unsigned', 'unsigned int',
           'char', 'unsigned char', 'uint8_t', 'uint16_t', 'int16_t', 'NVNdebugDomainId', 'NVNstorageClass'}


def die(msg):
    sys.exit(f'gen_cap_procs: {msg}')


# ---- names
def names_of(nx):  # noqa: C901
    srcs = {
        'dkb': [nx / 'dkb-ps5/runtime/nvn_procs.inc', nx / 'dkb-ps5/runtime/nvn_procs_nvn2.inc'],
        'orbitals': [nx / 'pmocer-latibro/runtime/gfx/nvn/procs/nvn_procs.inc',
                     nx / 'pmocer-latibro/runtime/gfx/nvn/procs/nvn2_procs.inc'],
    }
    names, nvn2 = set(), set()
    for tree, files in srcs.items():
        for f in files:
            if not f.exists():
                die(f'{f} is missing')
            found = set(re.findall(r'NVN_PROC\((\w+)\)', f.read_text()))
            names |= found
            if 'nvn2' in f.name:
                nvn2 |= found
    g = nx / 'Grapnel/host/nvn_native.c'
    if g.exists():
        names |= set(re.findall(r'\{"(nvn\w+)", n_\w+\}', g.read_text()))
    x = nx / 'nxnative/dm/gfx/nvn/names.txt'
    if x.exists():
        names |= {l.strip() for l in x.read_text().splitlines() if re.fullmatch(r'nvn\w+', l.strip())}
    names.add('nvnBootstrapLoader')
    return names, nvn2


# ---- nvn.h
def parse_nvn_h(path):
    text = path.read_text()
    flat = re.sub(r'\s+', ' ', re.sub(r'//[^\n]*|/\*.*?\*/', '', text, flags=re.S))
    protos = {}
    for ret, up, params in re.findall(r'typedef ([^;]*?)\(\*PFN(NVN\w+?)PROC\)\s*\(([^;]*)\);', flat):
        ps = [p.strip() for p in params.split(',')] if params.strip() not in ('', 'void') else []
        protos[up] = (ret.strip(), ps)
    structs = {}
    for body, name in re.findall(r'typedef struct\s*\w*\s*\{(.*?)\}\s*(NVN\w+);', text, re.S):
        b = re.sub(r'//[^\n]*|/\*.*?\*/', '', body, flags=re.S).strip()
        opaque = bool(re.fullmatch(r'(unsigned )?char (reserved|dummy)\[[^\]]+\];', re.sub(r'\s+', ' ', b)))
        structs[name] = {'opaque': opaque, 'dummy': 'dummy[' in b}
    enums = set(re.findall(r'\}\s*(NVN\w+);', flat)) - set(structs)
    typedefs = {n: t for t, n in re.findall(r'typedef (u?int\d+_t|void\*|uint8_t) (NVN\w+);', flat)}
    return protos, structs, enums, typedefs


def struct_sizes(nvn_h, structs):
    """sizeof of every struct, compiled with the host compiler (LP64, as AArch64 is for these types)."""
    with tempfile.TemporaryDirectory(dir=os.environ.get('TMPDIR')) as d:
        c = Path(d) / 's.c'
        lines = [f'#include "{nvn_h}"', '#include <stdio.h>', 'int main(void) {']
        lines += [f'    printf("{n} %zu\\n", sizeof({n}));' for n in sorted(structs)]
        lines += ['    return 0;', '}']
        c.write_text('\n'.join(lines) + '\n')
        exe = Path(d) / 's'
        p = subprocess.run(['cc', '-w', '-o', str(exe), str(c)], capture_output=True, text=True)
        if p.returncode:
            die('cannot compile the struct size probe:\n' + p.stderr)
        out = subprocess.run([str(exe)], capture_output=True, text=True, check=True).stdout
    return {a: int(b) for a, b in (l.split() for l in out.splitlines())}


# ---- overrides
def parse_opts(tokens):
    o = {}
    for t in tokens:
        k, _, v = t.partition('=')
        o[k] = v
    return o


def parse_kind(spec):
    """'obj:NVNtexture', 'handle:cmd', 'in:size=16:count=3:elem=bufrange', 'val' -> dict."""
    head, *rest = spec.split(':')
    if head not in KINDS:
        die(f'unknown argument kind {spec}')
    a = {'kind': head}
    for r in rest:
        if '=' in r:
            k, v = r.split('=', 1)
            a[k] = v
        elif head in ('obj', 'objarr'):
            a['type'] = r
        elif head == 'handle':
            a['handle'] = r
    return a


def load_sigs(path):
    ov = {'arg': {}, 'class': {}, 'flag': {}, 'own': {}, 'storage': {}, 'timeout': {}, 'sig': {}, 'size': {},
          'elem': {}}
    for n, line in enumerate(path.read_text().splitlines(), 1):
        line = line.split('#', 1)[0].strip()
        if not line:
            continue
        w = line.split()
        d = w[0]
        if d == 'arg':
            a = parse_kind(w[3])
            a.update(parse_opts(w[4:]))
            ov['arg'].setdefault(w[1], {})[int(w[2])] = a
        elif d == 'class':
            if w[2] not in CLASSES:
                die(f'{path.name}:{n}: class {w[2]}')
            ov['class'][w[1]] = w[2]
        elif d == 'flag':
            ov['flag'].setdefault(w[1], set()).update(w[2:])
        elif d == 'own':
            ov['own'][w[1]] = (w[2], [int(x) for x in w[3:]])
        elif d == 'storage':
            ov['storage'][w[1]] = (int(w[2]), int(w[3]))
        elif d == 'timeout':
            ov['timeout'][w[1]] = int(w[2])
        elif d == 'sig':
            ov['sig'][w[1]] = (parse_kind(w[2]), [parse_kind(x) for x in w[3:]])
        elif d == 'size':
            ov['size'][w[1]] = int(w[2], 0)
        elif d == 'elem':
            ov['elem'][w[1]] = w[2]
        else:
            die(f'{path.name}:{n}: unknown directive {d}')
    return ov


# ---- implementations
def expand(name):
    """nvnDeviceRegisterFastClear{Color,Colori}Index[X] -> every spelling."""
    parts = re.split(r'(\{[^}]*\}|\[[^\]]*\])', name)
    choices = []
    for p in parts:
        if p.startswith('{'):
            choices.append(p[1:-1].split(','))
        elif p.startswith('['):
            choices.append(['', p[1:-1]])
        else:
            choices.append([p])
    return [''.join(c) for c in itertools.product(*choices)]


def bodies(text, macro):
    """{name: body} for MACRO(name) { ... } definitions."""
    out = {}
    for m in re.finditer(macro + r'\((nvn\w+)\)\s*\{', text):
        i, depth = m.end(), 1
        while depth and i < len(text):
            depth += {'{': 1, '}': -1}.get(text[i], 0)
            i += 1
        out.setdefault(m.group(1), text[m.end():i - 1])
    return out


def tsv_protos(nx):
    """{name: (ret letter, arg letters)} from Recompia's NVN2 table, the rows whose signature can be trusted."""
    f = nx / 'Recompia/runtime/src/gfx/nvn/nvn2_procs.tsv'
    out = {}
    if not f.exists():
        return out
    for line in f.read_text().splitlines():
        w = line.split('\t')
        if line.startswith('#') or len(w) < 11 or w[0] == 'idx':
            continue
        name, ret, args, src, note = w[1], w[3], w[4], w[5], w[10]
        if src not in ('hexrays', 'sdk-verified') or 'unreliable' in note or 'S' in ret + args:
            continue
        out[name] = (ret, args)
    return out


TSV_KIND = {'p': 'ptr', 'i': 'val', 'l': 'val', 'f': 'f32', 'd': 'f64'}


def impl_sources(nx):
    dkb = sorted((nx / 'dkb-ps5/runtime').glob('nvn_*.c'))
    orb = sorted((nx / 'pmocer-latibro/runtime/gfx/nvn').glob('*/*.c'))
    gr = [nx / 'Grapnel/host/nvn_native.c']
    return [p for p in dkb + orb + gr if p.exists()]


def comment_protos(files):
    protos = {}
    pat = re.compile(r'//\s*((?:const\s+)?[A-Za-z_][\w ]*?[\s*]+)(nvn[A-Z][\w{},\[\]]*)\(([^)]*)\)')
    for f in files:
        for m in pat.finditer(f.read_text(errors='replace')):
            ret, name, params = m.group(1).strip(), m.group(2), m.group(3).strip()
            if '...' in params:
                continue
            ps = []
            for p in (params.split(',') if params and params != 'void' else []):
                p = p.strip()
                t = re.sub(r'(?<=[\s*])[a-z_]\w*$', '', p) if re.search(r'\S[\s*]+[a-z_]\w*$', p) else p
                ps.append(re.sub(r'\s*\*', '*', t).strip())
            for n in expand(name):
                protos.setdefault(n, (ret, ps))
    return protos


ACCESS = [
    (r'\barg_x\(c,\s*(\d+)\)', 'x'), (r'\bnvn_arg_bool\(c,\s*(\d+)\)', 'x'), (r'\barg_p\(c,\s*(\d+)\)', 'p'),
    (r'\barg_s\(c,\s*(\d+)\)', 'v'), (r'\barg_d\(c,\s*(\d+)\)', 'v'),
    (r'\bU64\((\d+)\)', 'x'), (r'\bU32\((\d+)\)', 'x'), (r'\bI\((\d+)\)', 'x'), (r'\bBOOL\((\d+)\)', 'x'),
    (r'\bARG\((\d+)\)', 'x'), (r'\bP\((\d+)\)', 'p'), (r'\bPN\((\d+),', 'p'), (r'\bF\((\d+)\)', 'v'),
    (r'\bc->x\[(\d+)\]', 'x'), (r'\bfl\(c,\s*(\d+)\)', 'v'),
]
HELPER = re.compile(r'\b(?!arg_x|arg_p|arg_s|arg_d|nvn_arg_bool|ret_x|ret_s|ret_d|fl|retf|gw|g2h|h2g)\w+\(\s*c\s*[,)]')


def infer(files):
    """{name: (nx, nv, pointer x indexes, returns float, opaque)} from the argument use of the implementations."""
    out = {}
    for f in files:
        text = f.read_text(errors='replace')
        for macro in ('NVN_API', 'NV'):
            for name, body in bodies(text, macro).items():
                xs, vs, ps = set(), set(), set()
                for pat, k in ACCESS:
                    for m in re.finditer(pat, body):
                        i = int(m.group(1))
                        (vs if k == 'v' else xs).add(i)
                        if k == 'p':
                            ps.add(i)
                opaque = bool(HELPER.search(body)) or (not xs and not vs)
                fret = bool(re.search(r'\bret_s\(|\bret_d\(|\bretf\(', body))
                prev = out.get(name)
                cur = (max(xs) + 1 if xs else 0, max(vs) + 1 if vs else 0, ps, fret, opaque)
                if prev is None or (prev[4] and not cur[4]) or (not cur[4] and cur[0] + cur[1] > prev[0] + prev[1]):
                    out[name] = cur
    return out


# ---- classification
def object_types(structs, sizes):
    return {n: sizes[n] for n, s in structs.items() if s['opaque'] and not s['dummy']}


def type_of_name(name, objs):
    """The object type whose procs the name belongs to: nvnTextureBuilderSetX -> NVNtextureBuilder."""
    best = None
    for t in objs:
        stem = 'nvn' + t[3].upper() + t[4:]
        if name.startswith(stem) and len(name) > len(stem) and name[len(stem)].isupper():
            if best is None or len(t) > len(best):
                best = t
    return best


def extra_types(names, objs):
    """Object types nvn.h lacks (NVN2): a prefix nvnXxx with an nvnXxxSetDefaults, Initialize or Finalize proc."""
    out = set()
    for n in names:
        m = re.match(r'nvn(\w+?)(SetDefaults|Initialize|Finalize)$', n)
        if m:
            t = 'NVN' + m.group(1)[0].lower() + m.group(1)[1:]
            if t not in objs:
                out.add(t)
    return out


def classify(name, obj):
    if name in ('nvnDeviceGetProcAddress', 'nvnBootstrapLoader'):
        return 'lookup'
    verb = name[len('nvn' + obj[3:]):] if obj else name[3:]
    if verb.startswith('Initialize'):
        return 'init'
    if verb == 'Finalize':
        return 'fini'
    if verb == 'SetDefaults':
        return 'defaults'
    if verb.startswith(('Get', 'Is')) or verb in ('Map',):
        return 'get'
    if obj == 'NVNcommandBuffer':
        return 'cmd'
    if obj == 'NVNqueue' and not verb.startswith('SetDebugLabel'):
        return 'queue'
    if obj in ('NVNtexture', 'NVNbuffer', 'NVNmemoryPool') and re.search(r'Texels|MappedRange', verb):
        return 'data'
    return 'other'


def ctype_arg(t, objs, structs, sizes, ov, prev, typedefs):
    """A C parameter type -> argument dict."""
    t = re.sub(r'\s+', ' ', t).strip()
    t = re.sub(r'\b(source|type|id|severity|message|user)$', '', t).strip()
    base = re.sub(r'\bconst\b', '', t).replace(' ', '')
    is_const = t.startswith('const')
    if base in ('float',):
        return {'kind': 'f32'}
    if base in ('double',):
        return {'kind': 'f64'}
    if base == 'NVNboolean':
        return {'kind': 'bool'}
    if base in ('NVNbufferAddress', 'NVNtextureAddress'):
        return {'kind': 'gpuaddr'}
    if base in HANDLES:
        return {'kind': 'handle', 'handle': HANDLES[base]}
    if base.startswith('PFNNVN') or base.endswith('CALLBACKPROC'):
        return {'kind': 'callback'}
    if base in ('char*', 'unsignedchar*') and is_const:
        return {'kind': 'str'}
    if base.endswith('**') or base.endswith('*const*'):
        el = base.rstrip('*').replace('const', '').rstrip('*')
        if el in objs:
            return {'kind': 'objarr', 'type': el, 'count': prev}
        return {'kind': 'ptr'}
    if base.endswith('*'):
        el = base[:-1]
        if el in objs:
            return {'kind': 'obj', 'type': el}
        if el in ('void', 'NVNsubroutineLinkageMapPtr'):
            return {'kind': 'ptr'}
        if el.startswith('NVN') and el not in structs and el not in ov['size'] and el not in ov['elem'] and \
                el not in typedefs and el != 'NVNboolean' and not re.search(r'(Mode|Type|Format|Flags|Func|Op|Target|Filter|'
                                                                            r'Swizzle|Stage|Face|Equation)$', el):
            return {'kind': 'obj', 'type': el}
        size = ov['size'].get(el) or (sizes.get(el) if el in structs and not structs[el]['dummy'] else None)
        if size is None and (el in SCALARS or el.startswith('NVN') and el not in structs):
            size = 8 if el in ('uint64_t', 'int64_t', 'size_t', 'ptrdiff_t', 'double') or \
                typedefs.get(el) in ('uint64_t', 'int64_t', 'void*') else 4
            if el == 'NVNboolean':
                size = 1
        if size is None:
            return {'kind': 'ptr'}
        a = {'kind': 'in' if is_const else 'out', 'size': str(size)}
        if el in ov['elem']:
            a['elem'] = ov['elem'][el]
        if is_const and el in ov['elem'] and prev is not None:
            a['count'] = str(prev)
        elif is_const and el in ('float', 'int', 'uint32_t'):
            a['mult'] = '4'   # a colour or a vec4 unless cap_sigs.txt says otherwise
        return a
    return {'kind': 'val'}


def build(nx, nvn_h):
    names, nvn2 = names_of(nx)
    protos, structs, enums, typedefs = parse_nvn_h(nvn_h)
    sizes = struct_sizes(nvn_h, structs)
    objs = object_types(structs, sizes)
    ov = load_sigs(SIGS)
    for t in extra_types(names, objs):
        objs[t] = 0
    files = impl_sources(nx)
    cprotos = comment_protos(files)
    tsv = tsv_protos(nx)
    inferred = infer(files)
    procs = []
    stats = {'nvn.h': 0, 'cap_sigs.txt': 0, 'nvn2_procs.tsv': 0, 'comment': 0, 'inferred': 0, 'raw': 0}
    for name in sorted(names):
        obj = type_of_name(name, objs)
        src = None
        ret, args = {'kind': 'void'}, []
        if name.upper() in protos:
            r, ps = protos[name.upper()]
            src = 'nvn.h'
        elif name in ov['sig']:
            ret, args = ov['sig'][name]
            ret, args = dict(ret), [dict(a) for a in args]
            src = 'cap_sigs.txt'
        elif name in tsv:
            r, ps = tsv[name]
            ret = {'kind': {'v': 'void', 'f': 'f32', 'd': 'f64', 'p': 'ptr'}.get(r, 'val')}
            args = [{'kind': TSV_KIND.get(c, 'val')} for c in ps]
            if obj and args and args[0]['kind'] == 'ptr':
                args[0] = {'kind': 'obj', 'type': obj}
            src = 'nvn2_procs.tsv'
        elif name in cprotos:
            r, ps = cprotos[name]
            src = 'comment'
        if src in ('nvn.h', 'comment'):
            args = []
            for i, p in enumerate(ps):
                prev = i - 1 if i and re.sub(r'\bconst\b', '', ps[i - 1]).strip() in ('int', 'size_t') else None
                args.append(ctype_arg(p, objs, structs, sizes, ov, prev, typedefs))
            rb = re.sub(r'\bconst\b', '', r).replace(' ', '')
            if rb == 'void':
                ret = {'kind': 'void'}
            elif rb in ('float',):
                ret = {'kind': 'f32'}
            elif rb == 'NVNboolean':
                ret = {'kind': 'bool'}
            elif rb in ('NVNbufferAddress', 'NVNtextureAddress'):
                ret = {'kind': 'gpuaddr'}
            elif rb in HANDLES:
                ret = {'kind': 'handle', 'handle': HANDLES[rb]}
            elif rb.endswith('*') and rb[:-1] in objs:
                ret = {'kind': 'obj', 'type': rb[:-1]}
            elif rb.endswith('*') or rb.startswith('PFN'):
                ret = {'kind': 'ptr'}
            else:
                ret = {'kind': 'val'}
        if src == 'comment' and obj and args and args[0]['kind'] in ('ptr', 'val', 'out', 'in'):
            args[0] = {'kind': 'obj', 'type': obj}
        flags = set()
        if src is None and name in inferred and not inferred[name][4]:
            nxr, nvr, ps, fret, _ = inferred[name]
            args = [{'kind': 'ptr' if i in ps else 'val'} for i in range(nxr)] + [{'kind': 'f32'}] * nvr
            if obj and args and args[0]['kind'] in ('ptr', 'val'):
                args[0] = {'kind': 'obj', 'type': obj}
            ret = {'kind': 'f32'} if fret else {'kind': 'val'}
            src = 'inferred'
            flags.add('CG_CAP_F_INFERRED')
        if src is None:
            src = 'raw'
            flags.add('CG_CAP_F_RAW')
        stats[src] += 1
        for i, a in ov['arg'].get(name, {}).items():
            if src == 'raw':
                continue
            while len(args) <= i:
                args.append({'kind': 'val'})
            args[i] = dict(a)
        cls = ov['class'].get(name) or classify(name, obj)
        for f in ov['flag'].get(name, ()):
            flags.add(FLAGS[f])
        if cls in ('queue', 'data', 'init'):
            flags.add('CG_CAP_F_SYNC')
        if 'CG_CAP_F_NOSYNC' in flags:
            flags.discard('CG_CAP_F_SYNC')
            flags.discard('CG_CAP_F_NOSYNC')
        own = ('none', [-1, -1, -1])
        if name in ov['own']:
            k, idx = ov['own'][name]
            own = (k, (idx + [-1, -1, -1])[:3])
        if name in ov['storage']:
            own = ('storage', list(ov['storage'][name]) + [-1])
        if name in ov['timeout']:
            own = ('timeout', [ov['timeout'][name], -1, -1])
        procs.append(dict(name=name, api=2 if name in nvn2 else 1, cls=cls, flags=flags, ret=ret, args=args,
                          own=own, src=src, obj=obj))
    return procs, objs, stats


def c_arg(a, types):
    k = KINDS[a['kind']]
    typ = 0
    if a['kind'] in ('obj', 'objarr'):
        typ = types.index(a['type']) + 1 if a.get('type') in types else 0
    elif a['kind'] == 'handle':
        typ = HANDLE_IDS.index(a.get('handle', 'none'))
    elif a['kind'] in ('in', 'out'):
        typ = ELEMS.index(a.get('elem', 'raw'))
    count = a.get('count')
    return '{%s, %d, %s, %d, %d}' % (k, typ, '-1' if count is None else count, int(a.get('mult', 1) or 1),
                                       int(a.get('size', 0) or 0))


def render(procs, objs, stats):
    types = sorted(objs)
    lines = ['// SPDX-License-Identifier: GPL-3.0-or-later',
             '// Generated by gfx/tools/gen_cap_procs.py from nvn.h (h1k421, MIT), gfx/tools/cap_sigs.txt and the',
             "// runtimes' implementations and name lists; do not edit. Signatures: " +
             ', '.join(f'{v} from {k}' for k, v in stats.items()) + '.',
             '// Included by gfx/cap/cap_sig.cpp, which defines the CG_CAP_* names (cap_sig.h).', '',
             '// Object types: name, bytes the game allocates (NVN1 sizes of nvn.h; the recorder host may override).',
             'static const CapObjType cap_obj_types[] = {', '    {"", 0},']
    lines += [f'    {{"{t}", {objs[t]:#x}}},' for t in types]
    lines += ['};', '', '// Arguments: {kind, type (object type, handle space or element rule), count argument, per-count multiplier,',
              '// bytes per element}.', 'static const CapArg cap_args[] = {']
    off, rows = 0, []
    for p in procs:
        p['first'] = off
        for a in p['args']:
            lines.append('    ' + c_arg(a, types) + ',')
            off += 1
    lines += ['    {CG_CAP_A_VOID, 0, -1, 1, 0},', '};', '',
              '// Procs: name, NVN version (2: only in the NVN2 lists), class, flags, return, first argument, argument count,',
              '// owned-memory or wait rule {kind, a, b, c}, where the signature came from.',
              'static const CapProc cap_procs[] = {']
    for p in procs:
        fl = ' | '.join(sorted(p['flags'])) or '0'
        ok, oi = p['own']
        rk = c_arg(p['ret'], types)
        lines.append(f'    {{"{p["name"]}", {p["api"]}, CG_CAP_C_{p["cls"].upper()}, {fl}, {rk}, {p["first"]}, '
                     f'{len(p["args"])}, {{CG_CAP_O_{ok.upper()}, {oi[0]}, {oi[1]}, {oi[2]}}}}},   // {p["src"]}')
    lines += ['};', '']
    return '\n'.join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--nx', default='/Volumes/Working/Git/nx', help='folder holding the runtimes\' trees')
    ap.add_argument('--check', action='store_true')
    args = ap.parse_args()
    nx = Path(args.nx)
    nvn_h = nx / 'dkb-ps5/runtime/nvn.h'
    if not nvn_h.exists():
        die(f'{nvn_h} is missing')
    procs, objs, stats = build(nx, nvn_h)
    text = render(procs, objs, stats)
    if args.check:
        sys.exit(0 if OUT.exists() and OUT.read_text() == text else 1)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(text)
    print(f'gen_cap_procs: {len(procs)} procs, {len(objs)} object types -> {OUT.relative_to(ROOT)} ({stats})')


if __name__ == '__main__':
    main()

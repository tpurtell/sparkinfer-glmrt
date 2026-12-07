"""Link already-exported SM120 objects for physical qualification, entirely on CPU."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

def link(root):
    manifest=json.loads((root/"manifest.json").read_bytes())
    if manifest["arch"] != "sm120" or manifest["role"] != "coordinator":
        raise ValueError("expected an SM120 coordinator qualification manifest")
    runtime=Path(subprocess.check_output([sys.executable,"-m","cutlass.cute.export.aot_config","--libdir"],text=True).strip())
    source=[]
    objects=[]
    for e in manifest["programs"]:
        name=e["name"]
        if not name.isidentifier():
            raise ValueError(f"invalid AOT program name {name!r}")
        obj=root/(name+".o")
        header=root/(name+".h")
        for p,key in ((obj,"object_sha256"),(header,"header_sha256")):
            if hashlib.sha256(p.read_bytes()).hexdigest() != e[key]:
                raise ValueError(f"{p}: AOT {key} mismatch")
        objects.append(str(obj))
        args=[f"void *p{i}" for i in range(len(e["pointers"]))]
        vals=[f"p{i}" for i in range(len(args))]
        source.append(f'#include "{name}.h"\nstatic {name}_Kernel_Module_t m_{name};\n'
                      f'extern "C" void load_{name}() {{ {name}_Kernel_Module_Load(&m_{name}); }}\n'
                      f'extern "C" int run_{name}({", ".join([*args,"int rows","cudaStream_t stream"])}) '
                      f'{{ return cute_dsl_{name}_wrapper(&m_{name},{", ".join([*vals,"rows","stream"])}); }}\n')
    bridge=root/"qualification.cc"
    bridge.write_text("".join(source))
    subprocess.run(["g++","-O2","-shared","-fPIC","-std=c++17","-I/usr/local/cuda/include",str(bridge),
                    *objects,"-L/usr/local/cuda/lib64","-lcudart",f"-L{runtime}","-lcute_dsl_runtime",
                    f"-Wl,-rpath,{runtime}","-Wl,-z,defs","-o",str(root/"qualification.so")],check=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    link(parser.parse_args().directory)

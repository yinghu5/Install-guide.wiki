Ying Hu (ying.hu@intel.com) provides the complete instructions to install pyTorch for dGPU on Endeavour. The BKM is based on 
 o	TensorFlow: https://gitlab.devtools.intel.com/tf/intel-tensorflow-gpu/-/blob/ats-perf-preview-ww33/README.md
 o	PyTorch: https://gitlab.devtools.intel.com/intel-pytorch-extension/gpu-extension-release/-/blob/preview2/README.md
 o	Tensorflow on endeavor: https://wiki.ith.intel.com/display/CRTDC/Installing+Intel+distribution+of+Tensorflow+on+Endeavor

## Background: 
1. As the Endeavor can’t access external network by http, developer can’t use PIP, conda to install new software.  Thus we have to build up one local machine, then package the environment and upload them to endeavor. (as Anant did in the install tensorflow on Endeavor guide https://wiki.ith.intel.com/display/CRTDC/Installing+Intel+distribution+of+Tensorflow+on+Endeavor)
2. Endeavor is running Cent OS, which is not in valid matrix of Intel AI tooklits Tensorflow and pyTorch, who are using Unbuntu 
3. Tensorflow and pyTorch depends on OS and system library,  so we must have one local machine with exact same OS and library on it. Otherwise, we need to build the Tensorflow and pyTorch on Endeavor

## On your local machine:

(Ideally match the OS on Endeavor) 
*  Download the Anaconda installer for Linux
   (Verify data integrity with SHA-256 : sha256sum Anaconda3-2020.02-Linux-x86_64.sh if needed)
* Install
  bash Anaconda3-2020.02-Linux-x86_64.sh
  (I recommend to use conda init, thus by default conda environment when you log into,  but you can also ignore the conda init and control the conda your self as Goswami, Subrata <subrata.goswami@intel.com> who developed a method to work with Conda on Endeavour - more information is here: https://gitlab.devtools.intel.com/subratag/environments/-/tree/master/endeavour/conda

* Navigate to directory anaconda3/bin

./conda create -n myvenv --copy anaconda
./conda activate myvenv
you can install some packages by conda install or pip install in the myvenv environment if you like
./conda install torchvision 
, which is needed later. 

* Prepare for install PyTorch for dGPU
1. (still not available) if intel oneAPI AI toolkit already had build-in PyTorch for dGPU, then follow the oneAI toolkits usage guide.
./activate myvenv
./conda install tensorflow  -c intel
./conda install PyTorch -c PyTorch
or directly source /opt/intel/oneapi/setup.up

2. As the release package of PyTorch for dGPU is not ready, we need build them step by step 
Please follow  https://gitlab.devtools.intel.com/intel-pytorch-extension/gpu-extension-release/-/blob/preview2/README.md
the main steps: 
2.1 Download source code of corresponding PyTorch

`git clone https://github.com/pytorch/pytorch.git -b v1.5.0`
`cd pytorch`
`git submodule update --init --recursive`

2.2 Download source code of Intel GPU Extension for PyTorch

`git clone https://gitlab.devtools.intel.com/subratag/environments.git -b preview2`
`cd gpu-extension-release`
`git submodule update --init --recursive`

2.3  patch pytorch
`cd pytorch`
`git am <PATH_To_gpu-extension-release>/torch_patches/*`

2.4 build PyTorch  
You can choose your favorite compiler for building PyTorch, which could be the same or different from the one for building Intel PyTorch Extension.
We recommend using GCC compiler for building PyTorch.
make sure you are in myvenv environment 
`conda activate myvenv`
`cd pytorch`
`python3 setup.py install `
if some python is missing, you can pip or conda install, then rebuild PyTorch till success

2.5 build Intel GPU Extension for PyTorch 
    * Here you need Intel DPC++ Compiler,  we assume you already have oneAPI base tools beta 09 installed.
    * set env.sh

`export DPCPP_ROOT=/${PATH_TO_Your_Compiler}/linux_prod/compiler/linux`
`export LD_LIBRARY_PATH=${DPCPP_ROOT}/lib:${DPCPP_ROOT}/compiler/lib/intel64_lin:${LD_LIBRARY_PATH}`
`export INTELOCLSDKROOT=${DPCPP_ROOT}`
`export PATH=${DPCPP_ROOT}/bin:$PATH`

   * Validate the dpcpp was works for example:
     // source file: device_enum.cpp
#include <CL/sycl.hpp>
#include <stdlib.h>
#include <iostream>

void enumDevices(void) {
  auto platform_list = cl::sycl::platform::get_platforms();
  int pidx = 1;
  for(const auto& platform : platform_list){
    auto device_list = platform.get_devices();
    int didx = 1;
    for(const auto& device : device_list){
      printf("platform-%d device-%d ...\n", pidx, didx);
      if (device.is_gpu()) {
        std::cout << device.get_info<cl::sycl::info::device::name>() << std::endl;
        std::cout << device.get_info<cl::sycl::info::device::vendor>() << std::endl;
      } else {
        printf("Non-GPU device\n");
      }
      didx++;
    }
    pidx++;
  }
}

int main() {
  enumDevices();
  return 0;
}
 
     clang++ -I $DPCPP_ROOT/include/sycl device_enum.cpp -L $DPCPP_ROOT/lib -fsycl -o device_enum
    ./device_enum

  platform-1 device-1 ...
  Non-GPU device
  platform-2 device-1 ...
  Intel(R) Gen9 HD Graphics NEO
  Intel(R) Corporation 
   * build 
make sure you are in myvenv environment by 
`conda activate myvenv` 
`cd gpu-extension-release`
`pip install -r requirements.txt`
`source ~/env.sh`  you create before 
`python3 setup.py install `
if some python is missing, you can pip or conda install, then rebuild till success

### Package the environment
* Note down the version of PyTorch and ipex
  conda list
it will show below 

torch                     1.5.0a0+94f2c5a          pypi_0    pypi
torch-ipex                0.1                      pypi_0    pypi
torchvision               0.6.0                  py38_cpu  [cpuonly] 
  and you can test get-start PyTorch program in the environment
* Find where the environments are stored with
./conda info

* The 1st value of key "envs directories" is the location. Go there and package the whole sub-folder named "myvenv" (the env name in previous step) into an archive.
cd /home/useraccount/anaconda/envs
tar -czvf myvenv.tar myvenv
* Copy the archive to your offline machine which can scp to Endeavor. 
* Also zip the contents in pkgs folder.

Ying Hu (ying.hu@intel.com) provides the instructions to install pyTorch for dGPU on Endeavour. The BKM is based on 
 o	TensorFlow: https://gitlab.devtools.intel.com/tf/intel-tensorflow-gpu/-/blob/ats-perf-preview-ww33/README.md
 o	PyTorch: https://gitlab.devtools.intel.com/intel-pytorch-extension/gpu-extension-release/-/blob/preview2/README.md
 o	Tensorflow on endeavor: https://wiki.ith.intel.com/display/CRTDC/Installing+Intel+distribution+of+Tensorflow+on+Endeavor

## Background: 
1. As the Endeavor can’t access external network by http, developer can’t use PIP, conda to install new software.  Thus we have to build up one local machine, then package the environment and upload them to endeavor. (as Anant did in the install tensorflow on Endeavor guide https://wiki.ith.intel.com/display/CRTDC/Installing+Intel+distribution+of+Tensorflow+on+Endeavor)
2. Endeavor is running Cent OS, which is not in valid matrix of Intel AI tooklits Tensorflow and pyTorch, who are using Unbuntu 
3. Tensorflow and pyTorch depends on OS and system library,  so we must have one local machine with exact same OS and library on it. Otherwise, we need to build the Tensorflow and pyTorch on Endeavor

## On your local machine:

(Ideally match the OS on Endeavor) 
### Prepare anaconda environment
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

### Build and Install PyTorch and PyTorch for dGPU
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
`     // source file: device_enum.cpp`
`#include <CL/sycl.hpp>`
`#include <stdlib.h>`
`#include <iostream>`

`void enumDevices(void) {`
  `auto platform_list = cl::sycl::platform::get_platforms();`
  `int pidx = 1;`
  `for(const auto& platform : platform_list){`
    `auto device_list = platform.get_devices();`
    `int didx = 1;`
    `for(const auto& device : device_list){`
      `printf("platform-%d device-%d ...\n", pidx, didx);`
      `if (device.is_gpu()) {`
        `std::cout << device.get_info<cl::sycl::info::device::name>() << std::endl;`
        `std::cout << device.get_info<cl::sycl::info::device::vendor>() << std::endl;`
      `} else {`
        `printf("Non-GPU device\n");`
      `}`
      `didx++;`
    `}`
    `pidx++;`
  `}`
`}`

`int main() {`
 ` `enumDevices();``
  `return 0;`
`}`
    *  build device_enum with DPCPP
     clang++ -I $DPCPP_ROOT/include/sycl device_enum.cpp -L $DPCPP_ROOT/lib -fsycl -o device_enum
    ./device_enum

  platform-1 device-1 ...
  Non-GPU device
  platform-2 device-1 ...
  Intel(R) Gen9 HD Graphics NEO
  Intel(R) Corporation 
   * build gpu-extension-release
   make sure you are in myvenv environment by 
`conda activate myvenv` 
`cd gpu-extension-release`
`pip install -r requirements.txt`
`source ~/env.sh`  you create before 
`python3 setup.py install `
if some python package is missing, you can pip or conda install, then rebuild till success

### Package the environment
* Note down the version of PyTorch and ipex
  conda list
it will show below 

torch                     1.5.0a0+94f2c5a          pypi_0    pypi
torch-ipex                0.1                      pypi_0    pypi
torchvision               0.6.0                  py38_cpu  [cpuonly] 
 * Validate get-start PyTorch program in the environment
   python PyTorch-helloword.py from oneAPI AI sample
* Find where the environments are stored with
./conda info

* The 1st value of key "envs directories" is the location. Go there and package the whole sub-folder named "myvenv" (the env name in previous step) into an archive.
cd /home/useraccount/anaconda/envs
tar -czvf myvenv.tar myvenv
* Also zip the contents in pkgs folder.
* Copy the archive to your offline machine which can scp to Endeavor. 

## On Endeavor:
### Get Endeavor access: https://wiki.ith.intel.com/display/CRTDC/Requesting+Access+to+Endeavour
access one Endeavor machine 
access the endeavor log in node:  eln6 : 
•	207.108.8.122 (eln6)
•	207.108.8.121 (eln5)

here i use putty to log into eln6  with socket5 proxy-shz.intel.com:1080


### Copy files/packages to Endeavor ( as you have limited /home/user space <100mb, preferably /global/panfs01/users/<username> (60G)

Here I use WinSCP to upload package to endeavor eln6   /global/panfs01/users/<username> 
1. upload Anaconda3-2020.02-Linux-x86_64.sh
2. upload myvenv.tar and pkg.tar
3. some device_num.cpp, PyTorch_Helloword.py, env.sh etc files
4. possibility, you may need the source code of PyTorch and gpu-extension-releases also in case your local machine is not same as Endeavor

### Prepare the environment on Endeavor.
1. Putty to eln6, then ssh est01  (for intel AI cluster)
2. cd  /global/panfs01/users/<username>
3. Install Anaconda3 in /global/panfs01/users/<username>/anaconda
  bash Anaconda3-2020.02-Linux-x86_64.sh
(I recommend to use conda init, thus by default conda environment when you log into,  but you can also ignore the conda init and control the conda your self as Goswami, Subrata <subrata.goswami@intel.com> who developed a method to work with Conda on Endeavour - more information is here: https://gitlab.devtools.intel.com/subratag/environments/-/tree/master/endeavour/conda)

4 Navigate to directory ananconda3/bin
Unzip contents from myvenvs.zip you created on local machine  into envs directory
Unzip contents created using pkgs from local machine in pkgs folder
 conda activate myvenv
 python PyTorch_Helloword.py( the cpu version may work. if no, then please go step 6 )

### Verify that when you run PyTorch for DG1 on Endeavor
 Please be aware of the opencl is in /opt/crtdc/opencl  and Oneapi is in /opt/intel/oneapi . A wiki with bkms and examples  (link)
   ssh est01
   bsub -P O -Is -t 20 -N 1 --constraint=clx8260dg1  -p dgq /bin/bash
   cd /global/panfs01/users/<username>
   conda activate myvenv
   source /opt/crtdc/opencl/2019-09-24/opencl/VAR.sh
   source env.sh (please edit it based on Endeavor environment)
   validate the ./device_enum
   python PyTorch_Helloword.py(cpu)
    export DNNL_VERBOSE=1
    python ipex.py (GPU, source code at end of the page) 
   if it is failed, then you may need to rebuild the PyTorch and gpu-extension-releases

### Rebuild the PyTorch and gpu-extension-releases in endeavor environment
   1. WinSCP upload the source code of PyTorch and gpu-extension-releases to  /global/panfs01/users/<username>
   2. log into enl06, ssh ets01  (you can build on that machine)
   3. cd /global/panfs01/users/<username>
   conda activate myvenv
   source /opt/crtdc/opencl/2019-09-24/opencl/VAR.sh
   source env.sh (please edit it based on Endeavor environment)
   validate the ./device_enum
   4. cd PyTorch 
       python setup.sh install
   5. cd  gpu-extension-release`
      `python setup.py install  
   6. go back the above validate PyTorch for GPU till success


`# ipex.py`

`import torch`
`import torch.nn as nn`
`from torch.utils import mkldnn`
`from torch.utils.data import Dataset, DataLoader`
`#import intel_pytorch_extension as ipex`
`import torch_ipex`
`dpcpp_device = torch.device("dpcpp")`

`'''`
`BS_TRAIN: Batch size for training data`
`BS_TEST:  Batch size for testing data`
`EPOCHNUM: Number of epoch for training`
`'''`
`BS_TRAIN = 50`
`BS_TEST  = 10`
`EPOCHNUM = 2`

`'''`
`TestDataset class is inherited from torch.utils.data.Dataset.`
`Since data for training involves data and ground truth, a flag "train" is defined in the initialization function. When train is True, instance of TestDataset gets a pair of training data and label data. When it is False, the instance gets data only for inference. Value of the flag "train" is set in __init__ function.`
`In __getitem__ function, data at index position is supposed to be returned.`
`__len__ function returns the overall length of the dataset.`
`'''`
`class TestDataset(Dataset):`
    `def __init__(self, train = True):`
        `super(TestDataset, self).__init__()`
        `self.train = train`

    `def __getitem__(self, index):`
        `if self.train:`
            `return torch.rand(3, 112, 112), torch.rand(6, 110, 110)`
        `else:`
            `return torch.rand(3, 112, 112)`

    `def __len__(self):`
        `if self.train:`
            `return 100`
        `else:`
            `return 20`

`'''`
`TestModel class is inherited from torch.nn.Module.`
`Operations that will be used in the topology are defined in __init__ function.`
`Input data x is supposed to be passed to the forward function. The topology is implemented in the forward function. When perform training/inference, the forward function will be called automatically by passing input data to a model instance.`
`'''`
`class TestModel(nn.Module):`
    `def __init__(self):`
        `super(TestModel, self).__init__()`
        `self.conv = nn.Conv2d(3, 6, 3)`
        `self.norm = nn.BatchNorm2d(6)`
        `self.relu = nn.ReLU()`

    `def forward(self, x):`
        `x = self.conv(x)`
        `x = self.norm(x)`
        `x = self.relu(x)`
        `return x`

`'''`
`Perform training and inference in main function`
`'''`
`def main():`
    `model = TestModel()`
    `test_data   = TestDataset(train=False)`
    `testLoader  = DataLoader(test_data, batch_size=BS_TEST)`
    `model.eval()`
    `model = model.to(dpcpp_device)`
    `for batch_index, data in enumerate(testLoader):`
        `y = model(data.to(dpcpp_device))`

`if __name__ == '__main__':`
    `main()`
    `print('[CODE_SAMPLE_COMPLETED_SUCCESFULLY]')`


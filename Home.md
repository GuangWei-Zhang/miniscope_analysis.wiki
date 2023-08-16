Installation

```
conda create --name miniscope python=3.8
```
```
conda activate miniscope
```

```
pip install ipykernel
```

```
python -m ipykernel install --user --name=miniscope
```

Download git before moving on: 
https://git-scm.com/download/win
use all default options during installation

```
git clone https://github.com/flatironinstitute/CaImAn.git
```
# Install relevant packages
```
cd CaImAn
pip install -r requirements.txt
```
# Install CaImAn package
```
pip install -e . 
```

# Install CaImAn manager for relevant datasets
```
python caimanmanager.py install --inplace
```

```
jupyter notebook
```
In the jupyter notebook

```
# some imports 
import cv2
import glob
import logging
import matplotlib.pyplot as plt
import numpy as np
import imageio
from IPython.display import HTML
from base64 import b64encode
import os
try:
    cv2.setNumThreads(0)
except:
    pass

try:
    if __IPYTHON__:
        # this is used for debugging purposes only. allows to reload classes
        # when changed
        get_ipython().magic('load_ext autoreload')
        get_ipython().magic('autoreload 2')
except NameError:
    pass

import caiman as cm
from caiman.motion_correction import MotionCorrect
from caiman.source_extraction.cnmf import cnmf as cnmf
from caiman.source_extraction.cnmf import params as params
from caiman.utils.utils import download_demo
from caiman.utils.visualization import plot_contours, nb_view_patches, nb_plot_contour
from caiman.summary_images import local_correlations_movie_offline
from scipy.ndimage import center_of_mass
from IPython.display import display, clear_output
```

```
def plot_results(cnm_obj, num_traces = 10, time_int=0.5, indexes=None):
  if indexes is None:
    indexes = cnm_obj.estimates.idx_components
  indexes = np.random.permutation(indexes)[:num_traces]
  masks = np.reshape(cnm_obj.estimates.A.toarray(),cnm_obj.estimates.dims+(-1,), order='F').transpose([2,0,1])  
  masks = masks[indexes] 
  C = cnm_obj.estimates.C[indexes]
  traces = C + cnm_obj.estimates.YrA[indexes]  
  
  for i in range(masks.shape[0]):  
    fig = plt.figure(constrained_layout=True,figsize=(16,6))
    gs = fig.add_gridspec(1, 3)
    ax1 = fig.add_subplot(gs[:1])
    ax2 = fig.add_subplot(gs[1:])            
    ax1.imshow(masks[i])  
    plt.axis('off')     
    ax2.plot(traces[i], label='traces')
    ax2.plot(C[i], label='denoised')   
    display(fig)
    clear_output(wait=True)    
    plt.pause(time_int)
    
 ```
```
logging.basicConfig(format= "%(relativeCreated)12d [%(filename)s:%(funcName)20s():%(lineno)s] [%(process)d] %(message)s",
                    # filename="/tmp/caiman.log",
                    level=logging.WARNING)
```

```
fnames = ['/content/1_Miniscope_crop_2.tif'] 
```
```
display_movie = True
if display_movie:
    m_orig = cm.load_movie_chain(fnames)
    ds_ratio = 0.2
    moviehandle = m_orig.resize(1, 1, ds_ratio)
    min_, max_ = np.percentile(moviehandle, 0.01), np.percentile(moviehandle, 99.99)
    moviehandle = np.array((moviehandle-min_)/(max_-min_)*255,dtype='uint8')
    imageio.mimwrite('/root/caiman_data/demo_movie.mp4', moviehandle, fps = 30,  quality=7)

mp4 = open('/root/caiman_data/demo_movie.mp4','rb').read()
data_url = "data:video/mp4;base64," + b64encode(mp4).decode()
HTML("""
<video width=400 controls>
      <source src="%s" type="video/mp4">
</video>
""" % data_url)
```



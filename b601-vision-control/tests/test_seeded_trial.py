import unittest
import numpy as np
from PIL import Image, ImageDraw
from isaac_adapter import random_left_layout
from image_task import blue_cap_components


class SeededTrialTests(unittest.TestCase):
    def test_environment_seeds_are_reproducible_distinct_and_on_platform(self):
        a=np.array(random_left_layout(0));b=np.array(random_left_layout(1))
        np.testing.assert_equal(a,random_left_layout(0))
        self.assertFalse(np.allclose(a,b))
        for seed in range(100):
            points=np.array(random_left_layout(seed))
            self.assertTrue(np.all(points[:,0]>=-.02) and np.all(points[:,0]<=.18))
            self.assertTrue(np.all(points[:,1]>=.26) and np.all(points[:,1]<=.54))
            self.assertGreater(np.linalg.norm(points[0,:2]-points[1,:2]),.10)
        with self.assertRaises(ValueError): random_left_layout(-1)

    def test_goal_selected_from_rgb_and_conveyor_caps_excluded(self):
        im=Image.new('RGB',(640,480),(200,200,200));draw=ImageDraw.Draw(im)
        for x,y in ((240,80),(280,140),(380,80),(240,360)):
            draw.ellipse([x-7,y-7,x+7,y+7],fill=(20,100,240))
        caps=blue_cap_components(np.array(im))
        self.assertEqual([c['center_uv'] for c in caps],[[240,80],[280,140]])
        self.assertEqual(blue_cap_components(np.full((480,640,3),255,np.uint8)),[])


if __name__=='__main__': unittest.main()

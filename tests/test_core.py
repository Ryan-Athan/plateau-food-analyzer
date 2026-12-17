import unittest
from services.nutrition import scale,serving_grams
from services.image_processing import analyze
from PIL import Image
class Tests(unittest.TestCase):
    def test_scale(self):
        self.assertEqual(scale(dict(calories=234,protein_g=3.4,carbs_g=24.5,fat_g=14.5),100,50)['calories'],468)
    def test_serving(self): self.assertEqual(serving_grams('1 piece (~50g)'),50)
    def test_dip(self):
        p,h,e,s=analyze(Image.new('RGB',(50,50),'red'));self.assertEqual(len(p),5);self.assertEqual(sum(h['Red']),2500)
if __name__=='__main__':unittest.main()

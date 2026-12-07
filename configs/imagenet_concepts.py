"""
ImageNet classes and their candidate concepts analysed with the `imagenet` preset, as found by the concept parser
(paper Sec. 3.2.2). The images and masks of every concept are read from the folders set by
`resolve_paths` in configs/configs.py.
"""

IMAGENET_CONCEPTS = {
    "fire_engine": ["fire truck", "truck", "fire engine", "street", "road", "building", "parking lot", "city street",
                    "people", "car", "man", "tree", "field", "ladder", "grass"],
}

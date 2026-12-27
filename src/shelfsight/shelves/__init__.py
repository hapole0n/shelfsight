"""Drawn shelves with exact boxes: products, scenes and the export to COCO."""

from shelfsight.shelves.products import PRODUCTS, Product
from shelfsight.shelves.scene import Gap, Item, Shelf, ShelfOptions, make_shelf

__all__ = ["PRODUCTS", "Gap", "Item", "Product", "Shelf", "ShelfOptions", "make_shelf"]

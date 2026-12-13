"""Application stages. Run order (see finder.BookFinder):

    preprocess -> spine_detection (shelf rows, spines) -> rectification -> text_enhance -> ocr
               -> upright_text (face-out covers) -> matching -> localize
"""

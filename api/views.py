# api/views.py
from rest_framework.decorators import api_view
from rest_framework.response import Response
from rest_framework import status
from django.core.files.storage import FileSystemStorage
import os
from django.conf import settings
from recipe_generator.recipe_generator import RecipeGenerator
import json

@api_view(['POST'])
def upload_image_api(request):
    """API endpoint to upload image (expects form-data 'image')"""
    if 'image' not in request.FILES:
        return Response({'success': False, 'error': 'No image provided'}, status=status.HTTP_400_BAD_REQUEST)

    image = request.FILES['image']
    upload_dir = os.path.join(settings.MEDIA_ROOT, 'uploads')
    os.makedirs(upload_dir, exist_ok=True)
    fs = FileSystemStorage(location=upload_dir)
    filename = fs.save(image.name, image)

    # Return consistent fields the front-end expects
    return Response({
        'success': True,
        'filename': filename,
        'url': fs.url(filename)
    })


@api_view(['POST'])
def generate_recipe_api(request):
    """API endpoint to generate recipe from an uploaded filename"""
    try:
        data = request.data
        filename = data.get('filename')

        if not filename:
            return Response({'success': False, 'error': 'No filename provided'}, status=status.HTTP_400_BAD_REQUEST)

        # instantiate generator (it will try to load index/tokenizer/model from media/models/)
        generator = RecipeGenerator()

        # If you have explicit model/tokenizer names, try to load them (non-fatal)
        model_path = os.path.join(settings.MEDIA_ROOT, 'models', 'real_recipe_model.h5')
        tokenizer_path = os.path.join(settings.MEDIA_ROOT, 'models', 'real_tokenizer.pkl')

        if os.path.exists(model_path) or os.path.exists(tokenizer_path):
            generator.load_model(model_file=model_path if os.path.exists(model_path) else None,
                                 tokenizer_file=tokenizer_path if os.path.exists(tokenizer_path) else None)

        # Build image path and check existence
        image_path = os.path.join(settings.MEDIA_ROOT, 'uploads', filename)
        if not os.path.exists(image_path):
            return Response({'success': False, 'error': f'Image file not found: {filename}'}, status=status.HTTP_400_BAD_REQUEST)

        recipe = generator.generate_recipe(image_path)

        return Response({
            'success': True,
            'recipe': recipe
        })

    except Exception as e:
        return Response({'success': False, 'error': str(e)}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)

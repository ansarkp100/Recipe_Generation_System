from django.shortcuts import render
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
from django.core.files.storage import FileSystemStorage
import os
import json
from .recipe_generator import RecipeGenerator
from django.conf import settings

def home(request):
    return render(request, 'home.html')

@csrf_exempt
def upload_image(request):
    if request.method == 'POST' and request.FILES.get('image'):
        image = request.FILES['image']
        fs = FileSystemStorage(location=os.path.join(settings.MEDIA_ROOT, 'uploads'))
        filename = fs.save(image.name, image)
        image_url = fs.url(filename)
        
        return JsonResponse({
            'success': True,
            'image_url': image_url,
            'filename': filename
        })
    
    return JsonResponse({'success': False, 'error': 'No image uploaded'})

@csrf_exempt
def generate_recipe(request):
    if request.method == 'POST':
        data = json.loads(request.body)
        filename = data.get('filename')
        
        if not filename:
            return JsonResponse({'success': False, 'error': 'No filename provided'})
        
        try:
            # Initialize recipe generator
            generator = RecipeGenerator()
            
            # NO NEED TO PASS model_path - generator.load_model() takes no arguments
            # It will automatically look for models in media/models/
            
            # Generate recipe
            image_path = os.path.join(settings.MEDIA_ROOT, 'uploads', filename)
            recipe = generator.generate_recipe(image_path)
            
            return JsonResponse({
                'success': True,
                'recipe': recipe
            })
            
        except Exception as e:
            return JsonResponse({'success': False, 'error': str(e)})
    
    return JsonResponse({'success': False, 'error': 'Invalid request method'})
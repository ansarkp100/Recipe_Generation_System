from django.urls import path
from . import views

urlpatterns = [
    path('generate-recipe/', views.generate_recipe_api, name='generate_recipe_api'),
    path('upload-image/', views.upload_image_api, name='upload_image_api'),
]
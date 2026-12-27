from django.urls import path

from . import views

app_name = 'scanner'

urlpatterns = [
    path('', views.scan_upload, name='upload'),
    path('<int:pk>/', views.scan_detail, name='detail'),
    path('<int:pk>/rescan/', views.scan_rescan, name='rescan'),
    path('api/', views.scan_list, name='list'),
]

"""
URL configuration for nmr_core_system project.

The `urlpatterns` list routes URLs to views. For more information please see:
    https://docs.djangoproject.com/en/6.0/topics/http/urls/
Examples:
Function views
    1. Add an import:  from my_app import views
    2. Add a URL to urlpatterns:  path('', views.home, name='home')
Class-based views
    1. Add an import:  from other_app.views import Home
    2. Add a URL to urlpatterns:  path('', Home.as_view(), name='home')
Including another URLconf
    1. Import the include() function: from django.urls import include, path
    2. Add a URL to urlpatterns:  path('blog/', include('blog.urls'))
"""
from django.contrib import admin
from django.urls import path, include, re_path
from django.conf import settings
from django.conf.urls.static import static
from django.shortcuts import redirect
from django.views.static import serve as _static_serve

# Admin redirect function
def admin_redirect_view(request):
    return redirect('/')

urlpatterns = [
    path('admin/', admin.site.urls),  # Django admin：管理员审批用户、管理任务
    path('', include('core_detection.urls')),
]

## 用户 2026-12-08：切 DEBUG=False（B 方案）后 media 不再由 static() 兜底，
#   上传文件的 /media/ URL 改用 django.views.static.serve 无条件服务
#   （内网工具站可接受；生产级替代是 nginx，WhiteNoise 只接管 /static/）。
urlpatterns += [
    re_path(r'^media/(?P<path>.*)$', _static_serve,
            {'document_root': settings.MEDIA_ROOT}),
]

if settings.DEBUG:
    urlpatterns += static(settings.STATIC_URL, document_root=settings.STATIC_ROOT)

from app.blueprints.media_common.routes import create_media_blueprint

# Create the silo blueprint using the common factory
silo_bp = create_media_blueprint("silo", "/silo")

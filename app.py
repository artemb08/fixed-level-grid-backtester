from flask import Flask, jsonify, request
from flask_cors import CORS
import json
from pathlib import Path
from datetime import datetime, date

app = Flask(__name__)
CORS(app)  # Разрешить запросы от Mini App

DATA_DIR = Path("../data")
DATA_DIR.mkdir(exist_ok=True)


def get_user_file(user_id):
    return DATA_DIR / f"plans_user_{user_id}.json"


# ===== API ENDPOINTS =====

@app.route('/api/health', methods=['GET'])
def health():
    return jsonify({"status": "ok"})


@app.route('/api/children/<int:user_id>', methods=['GET'])
def get_children(user_id):
    """Получить всех детей пользователя"""
    file = get_user_file(user_id)
    if not file.exists():
        return jsonify({})

    data = json.loads(file.read_text(encoding='utf-8'))
    return jsonify(data)


@app.route('/api/children/<int:user_id>/<child_id>', methods=['GET'])
def get_child(user_id, child_id):
    """Получить конкретного ребёнка"""
    file = get_user_file(user_id)
    if not file.exists():
        return jsonify({"error": "Not found"}), 404

    data = json.loads(file.read_text(encoding='utf-8'))
    if child_id not in data:
        return jsonify({"error": "Child not found"}), 404

    return jsonify(data[child_id])


@app.route('/api/children/<int:user_id>', methods=['POST'])
def add_child(user_id):
    """Добавить/обновить ребёнка"""
    file = get_user_file(user_id)

    # Загрузи существующие данные
    if file.exists():
        data = json.loads(file.read_text(encoding='utf-8'))
    else:
        data = {}

    # Получи данные из запроса
    child_data = request.json
    child_id = child_data['child_id']

    # Сохрани
    data[child_id] = child_data
    file.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')

    return jsonify({"status": "ok", "child_id": child_id})


@app.route('/api/children/<int:user_id>/<child_id>', methods=['DELETE'])
def delete_child(user_id, child_id):
    """Удалить ребёнка"""
    file = get_user_file(user_id)
    if not file.exists():
        return jsonify({"error": "Not found"}), 404

    data = json.loads(file.read_text(encoding='utf-8'))
    if child_id in data:
        del data[child_id]
        file.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')

    return jsonify({"status": "ok"})


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)

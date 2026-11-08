def test_healthcheck(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}

def test_get_user_top_rated(client):
    response = client.get("/users/1/top-rated?top_k=5")
    assert response.status_code == 200
    data = response.json()
    assert data["userId"] == 1
    assert len(data["top_rated"]) == 1
    assert data["top_rated"][0]["movieId"] == 101
    assert data["top_rated"][0]["title"] == "The Matrix"
    assert data["top_rated"][0]["rating"] == 5.0

def test_get_user_top_rated_not_found(client):
    response = client.get("/users/999/top-rated")
    assert response.status_code == 404
    assert response.json()["detail"] == "User not found"

def test_get_recommendations(client):
    # Tests that the endpoint fetches user, runs mocked inference, and filters watched movies
    response = client.get("/recommendations/1?top_k=5")
    assert response.status_code == 200
    data = response.json()
    assert data["userId"] == 1
    # Should recommend Toy Story because Matrix is already rated
    assert len(data["recommendations"]) == 1
    assert data["recommendations"][0]["movieId"] == 102
    assert data["recommendations"][0]["title"] == "Toy Story"

def test_get_recommendations_not_found(client):
    response = client.get("/recommendations/999")
    assert response.status_code == 404

def test_get_recommendations_by_demographics(client):
    payload = {
        "gender": "M",
        "age": 25,
        "occupation": 12,
        "top_k": 5
    }
    response = client.post("/recommendations/demographics", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["userId"] is None
    assert len(data["recommendations"]) == 1
    assert data["recommendations"][0]["movieId"] == 102

def test_get_recommendations_by_demographics_invalid_age(client):
    payload = {
        "gender": "M",
        "age": 99,  # Invalid age category
        "occupation": 12,
        "top_k": 5
    }
    response = client.post("/recommendations/demographics", json=payload)
    assert response.status_code == 400
    assert "Age must be one of" in response.json()["detail"]

def test_get_recommendations_by_demographics_invalid_gender(client):
    payload = {
        "gender": "X",  # Invalid gender
        "age": 25,
        "occupation": 12,
        "top_k": 5
    }
    response = client.post("/recommendations/demographics", json=payload)
    assert response.status_code == 400
    assert response.json()["detail"] == "Gender must be 'F' or 'M'"